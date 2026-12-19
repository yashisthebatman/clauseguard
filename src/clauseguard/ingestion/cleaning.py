"""Cleaning pipeline for raw extracted text (official PDFs are messy).

Operates on the page-marked Markdown produced by the parser
(``<!-- page: N -->`` separators) and fixes the artifacts that break
retrieval on gazette PDFs:

- running headers/footers repeated across pages (page numbers digits are
  normalised away before counting, so "no. 42" variants still match)
- standalone page-number lines
- words hyphenated across line/page breaks ("ratifi-\\ncation")
- watermark-line junk (near-constant-character lines)
- ligatures / unicode variants (NFKC), collapsed blank lines, double spaces

Tables (lines starting with ``|``) and headings are never removed.
Cleaned output feeds the same element splitter as before, so citations
keep their original page numbers.
"""

import re
import unicodedata
from dataclasses import dataclass

PAGE_MARKER = re.compile(r"<!--\s*page:\s*(\d+)\s*-->")
_HYPHEN_JOIN = re.compile(r"([A-Za-z])-\n([a-z])")


@dataclass
class CleaningReport:
    pages: int = 0
    lines_total: int = 0
    header_footer_lines_removed: int = 0
    page_number_lines_removed: int = 0
    watermark_lines_removed: int = 0
    hyphen_joins: int = 0
    chars_before: int = 0
    chars_after: int = 0

    def as_dict(self) -> dict:
        return {
            "pages": self.pages,
            "lines_total": self.lines_total,
            "header_footer_lines_removed": self.header_footer_lines_removed,
            "page_number_lines_removed": self.page_number_lines_removed,
            "watermark_lines_removed": self.watermark_lines_removed,
            "hyphen_joins": self.hyphen_joins,
            "chars_before": self.chars_before,
            "chars_after": self.chars_after,
        }


def _split_pages(markdown: str) -> list[tuple[int | None, str]]:
    """Return [(page_no, body), ...] preserving order; preamble page=None."""
    parts: list[tuple[int | None, str]] = []
    pos = 0
    matches = list(PAGE_MARKER.finditer(markdown))
    if not matches:
        return [(None, markdown)]
    if matches[0].start() > 0:
        parts.append((None, markdown[:matches[0].start()]))
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(markdown)
        parts.append((int(m.group(1)), markdown[m.end():end]))
    _ = pos
    return parts


def _norm_for_repeat(line: str) -> str:
    return re.sub(r"\d+", "#", re.sub(r"\s+", " ", line.strip().lower()))


def _is_watermark(line: str) -> bool:
    stripped = line.strip()
    return bool(stripped) and len(stripped) > 12 and len(set(stripped)) <= 3


def clean_markdown(markdown: str) -> tuple[str, CleaningReport]:
    report = CleaningReport(chars_before=len(markdown))
    text = unicodedata.normalize("NFKC", markdown)
    pages = _split_pages(text)
    report.pages = sum(1 for p, _ in pages if p is not None) or 1

    page_lines: list[tuple[int | None, list[str]]] = []
    from collections import Counter

    repeat_counter: Counter = Counter()
    for page_no, body in pages:
        lines = [ln.rstrip() for ln in body.splitlines()]
        page_lines.append((page_no, lines))
        report.lines_total += len(lines)
        seen_on_page = set()
        for ln in lines:
            key = _norm_for_repeat(ln)
            if key and key not in seen_on_page and not ln.startswith(("|", "#")):
                repeat_counter[key] += 1
                seen_on_page.add(key)

    # a line is a running header/footer if it appears (digits-normalised)
    # on >=40% of pages (and at least 2 pages)
    threshold = max(2, int(0.4 * report.pages)) if report.pages >= 2 else None
    repeated = {k for k, c in repeat_counter.items() if threshold is not None and c >= threshold and len(k) <= 120}

    out_pages: list[str] = []
    for page_no, lines in page_lines:
        kept: list[str] = []
        for ln in lines:
            stripped = ln.strip()
            if stripped and not ln.startswith(("|", "#")):
                if re.fullmatch(r"(\d+|page\s+\d+(\s+of\s+\d+)?)", stripped, re.IGNORECASE):
                    report.page_number_lines_removed += 1
                    continue
                if _norm_for_repeat(ln) in repeated:
                    report.header_footer_lines_removed += 1
                    continue
                if _is_watermark(ln):
                    report.watermark_lines_removed += 1
                    continue
            kept.append(re.sub(r"[ \t]{2,}", " ", ln))
        body = "\n".join(kept)
        body, n_joins = _HYPHEN_JOIN.subn(r"\1\2", body)
        report.hyphen_joins += n_joins
        body = re.sub(r"\n{3,}", "\n\n", body).strip("\n")
        marker = f"<!-- page: {page_no} -->\n" if page_no is not None else ""
        out_pages.append(marker + body)

    cleaned = "\n".join(out_pages).strip() + "\n"
    report.chars_after = len(cleaned)
    return cleaned, report
