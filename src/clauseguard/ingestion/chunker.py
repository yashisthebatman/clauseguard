"""Parent-child (hierarchical) structural chunking.

Tables are never split mid-row without repeating the header row. Child
chunks (~300-450 tokens) are indexed for precision; each links to a parent
section chunk (~1,000-1,400 tokens) that is expanded at generation time.
"""

import hashlib
import re
from dataclasses import dataclass, field

from clauseguard.ingestion.parser import Element, ParsedDocument


def approx_tokens(text: str) -> int:
    return max(1, int(len(re.findall(r"\S+", text)) * 1.3))


def content_hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


@dataclass
class Chunk:
    chunk_id: str
    parent_id: str
    text: str
    doc_id: str
    source_file: str
    page_number: int
    section_ref: str
    effective_fy: str
    doc_type: str
    status: str  # active | superseded
    chunk_type: str  # text | table
    content_hash: str
    # filled in by parent expansion / indexing
    parent_text: str = ""
    embedding: list[float] = field(default_factory=list)

    def payload(self) -> dict:
        return {k: getattr(self, k) for k in
                ("chunk_id", "parent_id", "doc_id", "source_file", "page_number",
                 "section_ref", "effective_fy", "doc_type", "status", "chunk_type", "content_hash")}


def _split_table(table_text: str, max_tokens: int) -> list[str]:
    """Split an oversized table on row boundaries, repeating the header."""
    lines = [line for line in table_text.splitlines() if line.strip()]
    if len(lines) < 3 or approx_tokens(table_text) <= max_tokens:
        return [table_text]
    header, sep, rows = lines[0], lines[1], lines[2:]
    out: list[str] = []
    cur: list[str] = []
    for row in rows:
        block = "\n".join([header, sep, *cur, row])
        if cur and approx_tokens(block) > max_tokens:
            out.append("\n".join([header, sep, *cur]))
            cur = [row]
        else:
            cur.append(row)
    if cur:
        out.append("\n".join([header, sep, *cur]))
    return out


def _split_text(text: str, max_tokens: int) -> list[str]:
    if approx_tokens(text) <= max_tokens:
        return [text]
    # sentence-aware greedy packing, hard-wrapped at word level as a safety net
    sentences = re.split(r"(?<=[.!?])\s+", text)
    out: list[str] = []
    cur: list[str] = []
    for s in sentences:
        if cur and approx_tokens(" ".join([*cur, s])) > max_tokens:
            out.append(" ".join(cur))
            cur = [s]
        else:
            cur.append(s)
    if cur:
        out.append(" ".join(cur))
    # any still-oversized piece (e.g. one very long sentence) gets word-split
    final: list[str] = []
    budget_words = max(50, int(max_tokens / 1.3))
    for piece in out:
        ws = piece.split()
        if len(ws) <= budget_words:
            final.append(piece)
        else:
            for i in range(0, len(ws), budget_words):
                final.append(" ".join(ws[i:i + budget_words]))
    return final


def chunk_document(doc: ParsedDocument, child_tokens: int = 400,
                   parent_tokens: int = 1200) -> list[Chunk]:
    meta = doc.metadata
    fy = str(meta.get("effective_fy", "2025-26"))
    doc_type = str(meta.get("doc_type", "finance_act"))
    status = str(meta.get("status", "active"))
    doc_id = str(meta.get("doc_id", doc.source_file))

    chunks: list[Chunk] = []
    counter = 0  # global per-document child counter: IDs must never collide

    def add_children(text: str, el: Element, parent_id: str, parent_text: str):
        nonlocal counter
        pieces = _split_table(text, child_tokens) if el.kind == "table" else _split_text(text, child_tokens)
        for piece in pieces:
            cid = f"{doc_id}::c{counter}"
            counter += 1
            chunks.append(Chunk(
                chunk_id=cid, parent_id=parent_id, text=piece, doc_id=doc_id,
                source_file=doc.source_file, page_number=el.page_number,
                section_ref=el.section_ref, effective_fy=fy, doc_type=doc_type,
                status=status, chunk_type=el.kind, content_hash=content_hash(piece),
                parent_text=parent_text,
            ))

    # group consecutive elements sharing a heading path into parents
    groups: dict[str, list[Element]] = {}
    order: list[str] = []
    for el in doc.elements:
        key = el.heading_path or el.section_ref
        groups.setdefault(key, [])
        if key not in order:
            order.append(key)
        groups[key].append(el)

    for gi, key in enumerate(order):
        els = groups[key]
        # bucket elements into parent-sized groups; a single oversized
        # element is sliced into its own parent buckets. Every child then
        # belongs to exactly one parent that actually contains its text.
        buckets: list[list[tuple[Element, str]]] = []
        cur: list[tuple[Element, str]] = []
        cur_tokens = 0
        for el in els:
            et = approx_tokens(el.text)
            if et > parent_tokens:
                if cur:
                    buckets.append(cur)
                    cur, cur_tokens = [], 0
                for piece in _split_text(el.text, parent_tokens):
                    buckets.append([(el, piece)])
                continue
            if cur and cur_tokens + et > parent_tokens:
                buckets.append(cur)
                cur, cur_tokens = [], 0
            cur.append((el, el.text))
            cur_tokens += et
        if cur:
            buckets.append(cur)

        for pi, bucket in enumerate(buckets):
            parent_id = f"p{gi}-{pi}"
            parent_text = "\n\n".join(t for _, t in bucket)
            for el, text in bucket:
                add_children(text, el, parent_id, parent_text)
    return chunks


def fixed_size_chunks(doc: ParsedDocument, size_tokens: int = 400) -> list[Chunk]:
    """Baseline ablation chunker: naive fixed-size split, tables destroyed."""
    meta = doc.metadata
    fy = str(meta.get("effective_fy", "2025-26"))
    doc_type = str(meta.get("doc_type", "finance_act"))
    status = str(meta.get("status", "active"))
    doc_id = str(meta.get("doc_id", doc.source_file))
    full = "\n\n".join(e.text for e in doc.elements)
    pieces = _split_text(full, size_tokens)
    out: list[Chunk] = []
    for i, piece in enumerate(pieces):
        out.append(Chunk(
            chunk_id=f"{doc_id}::fixed::{i}", parent_id=f"{doc_id}::fixed::{i}",
            text=piece, doc_id=doc_id, source_file=doc.source_file, page_number=1,
            section_ref=str(meta.get("doc_title", doc_id)), effective_fy=fy,
            doc_type=doc_type, status=status,
            chunk_type="table" if "|" in piece else "text",
            content_hash=content_hash(piece), parent_text=piece,
        ))
    return out
