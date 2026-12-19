"""Layout-aware document parsing.

Primary path: **Docling** (IBM) — preserves reading order, section hierarchy
and Markdown tables. If Docling (or its deps) are unavailable, fall back to
PyMuPDF page extraction. Markdown/text sources (used for the bundled sample
corpus and tests) go through the same structural splitter.
"""

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from clauseguard.ingestion.cleaning import clean_markdown
from clauseguard.telemetry.tracing import get_logger, get_tracer

log = get_logger("clauseguard.parser")
tracer = get_tracer("clauseguard.parser")

_FRONTMATTER = re.compile(r"^---\n(.*?)\n---\n", re.DOTALL)
_HEADING = re.compile(r"^(#{1,6})\s+(.*)$")


@dataclass
class Element:
    text: str
    page_number: int
    section_ref: str
    heading_path: str
    kind: str  # text | table


@dataclass
class ParsedDocument:
    source_file: str
    elements: list[Element]
    metadata: dict = field(default_factory=dict)
    markdown: str = ""


def _parse_frontmatter(text: str) -> tuple[dict, str]:
    m = _FRONTMATTER.match(text)
    if not m:
        return {}, text
    meta: dict = {}
    for line in m.group(1).splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            meta[k.strip()] = v.strip().strip('"').strip("'")
    return meta, text[m.end():]


_HEURISTIC_HEADING = re.compile(
    r"^((?:Section|Chapter|Schedule|Article|PART)\b.*|[A-Z][A-Z0-9 ,\-()]{7,79})$")


def markdown_to_elements(markdown: str, source_file: str,
                         preset_meta: dict | None = None) -> tuple[list[Element], dict]:
    """Split Markdown into text/table elements with heading hierarchy.

    Plain-text PDF extraction (PyMuPDF fallback) has no ``#`` headings;
    short statutory-looking lines after a blank line ("Section 16 …",
    ALL-CAPS titles) are treated as headings so sections stay separated.
    """
    fm_meta, body = _parse_frontmatter(markdown)
    meta = {**(preset_meta or {}), **fm_meta}
    elements: list[Element] = []
    heading_path: list[str] = []
    current_section = meta.get("doc_title", Path(source_file).stem)
    buf: list[str] = []
    page = 1

    def flush():
        text = "\n".join(buf).strip()
        if text:
            kind = "table" if _is_table(text) else "text"
            elements.append(Element(text=text, page_number=page,
                                    section_ref=current_section,
                                    heading_path=" > ".join(heading_path), kind=kind))
        buf.clear()

    prev_blank = True
    for line in body.splitlines():
        hm = _HEADING.match(line)
        if hm:
            flush()
            level = len(hm.group(1))
            title = hm.group(2).strip()
            heading_path = heading_path[:level - 1] + [title]
            current_section = title
            prev_blank = False
            continue
        stripped = line.strip()
        if (prev_blank and stripped and len(stripped) <= 80
                and _HEURISTIC_HEADING.match(stripped)
                and not stripped.startswith("|")):
            flush()
            heading_path = [stripped]
            current_section = stripped
            prev_blank = False
            continue
        prev_blank = not stripped
        pm = re.match(r"<!--\s*page:\s*(\d+)\s*-->", line.strip())
        if pm:
            flush()
            page = int(pm.group(1))
            continue
        buf.append(line)
    flush()
    return elements, meta


def _is_table(text: str) -> bool:
    lines = [line for line in text.splitlines() if line.strip()]
    return bool(lines) and all(line.lstrip().startswith("|") for line in lines[:2]) and len(lines) >= 2


def parse_markdown_text(text: str, source_file: str, extra_metadata: dict | None = None) -> ParsedDocument:
    # cleaning runs before structural splitting: running headers/footers,
    # hyphenation and whitespace artifacts from PDF extraction would
    # otherwise fragment sections and pollute chunks
    cleaned, report = clean_markdown(text)
    elements, meta = markdown_to_elements(cleaned, source_file, preset_meta=extra_metadata)
    if extra_metadata:
        meta.update(extra_metadata)  # sidecar metadata wins over frontmatter
    meta["cleaning"] = report.as_dict()
    return ParsedDocument(source_file=source_file, elements=elements, metadata=meta, markdown=cleaned)


def load_sidecar(path: Path) -> dict:
    """<file>.meta.json next to the source (written by scripts/fetch_official.py)."""
    sidecar = Path(str(path) + ".meta.json")
    if sidecar.exists():
        try:
            return json.loads(sidecar.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            log.warning("bad sidecar %s: %s", sidecar, exc)
    return {}


def _parse_pdf_docling(path: Path) -> str:
    from docling.document_converter import DocumentConverter  # lazy, heavy

    result = DocumentConverter().convert(str(path))
    return result.document.export_to_markdown()


def _parse_pdf_pymupdf(path: Path) -> str:
    import fitz  # PyMuPDF, lazy

    parts: list[str] = []
    with fitz.open(str(path)) as doc:
        for i, page in enumerate(doc, start=1):
            parts.append(f"<!-- page: {i} -->\n{page.get_text()}")
    return "\n".join(parts)


def parse_file(path: Path | str) -> ParsedDocument:
    path = Path(path)
    with tracer.start_as_current_span("parse.document") as span:
        span.set_attribute("source_file", path.name)
        suffix = path.suffix.lower()
        sidecar = load_sidecar(path)
        if suffix in {".md", ".markdown", ".txt"}:
            doc = parse_markdown_text(path.read_text(encoding="utf-8"), path.name, sidecar)
        elif suffix == ".pdf":
            markdown: str | None = None
            try:
                markdown = _parse_pdf_docling(path)
            except Exception as exc:  # Docling absent/broken -> fallback  # noqa: BLE001
                log.warning("Docling unavailable (%s); falling back to PyMuPDF", exc)
                markdown = _parse_pdf_pymupdf(path)
            doc = parse_markdown_text(markdown, path.name, sidecar)
        else:
            raise ValueError(f"Unsupported file type: {path.suffix}")
        span.set_attribute("elements", len(doc.elements))
        log.info("parsed", extra={"extra_fields": {"file": path.name, "elements": len(doc.elements)}})
        return doc
