from clauseguard.ingestion.chunker import chunk_document, fixed_size_chunks
from clauseguard.ingestion.parser import parse_markdown_text

MD = """---
doc_id: t1
effective_fy: "2025-26"
doc_type: finance_act
status: active
---
# Section 115BAC Slabs

| Slab | Rate |
|---|---|
| 0-4L | Nil |
| 4-6L | 5% |
| 6-8L | 10% |

Some explanatory text about the slabs and how they apply to individuals.
"""


def test_table_preserved_intact():
    doc = parse_markdown_text(MD, "t.md")
    chunks = chunk_document(doc, child_tokens=400)
    tables = [c for c in chunks if c.chunk_type == "table"]
    assert tables, "expected a table chunk"
    joined = "\n".join(c.text for c in tables)
    assert "| 0-4L | Nil |" in joined and "| 6-8L | 10% |" in joined


def test_table_split_repeats_header():
    rows = "\n".join(f"| Row {i} | Value {i} |" for i in range(60))
    md = f"# Big Table\n\n| A | B |\n|---|---|\n{rows}\n"
    doc = parse_markdown_text(md, "big.md")
    chunks = chunk_document(doc, child_tokens=60)
    tables = [c for c in chunks if c.chunk_type == "table"]
    assert len(tables) > 1
    for t in tables:
        assert t.text.startswith("| A | B |"), "header must repeat on every split piece"


def test_metadata_attached():
    doc = parse_markdown_text(MD, "t.md")
    chunks = chunk_document(doc)
    assert chunks and chunks[0].effective_fy == "2025-26"
    assert chunks[0].status == "active"
    assert chunks[0].content_hash


def test_parent_child_linkage():
    doc = parse_markdown_text(MD, "t.md")
    chunks = chunk_document(doc)
    assert all(c.parent_id for c in chunks)
    assert all(c.parent_text for c in chunks)


def test_child_ids_unique_for_large_sections():
    # regression: sections with many elements (real gazette PDFs) used to
    # generate colliding chunk IDs, silently overwriting vectors in the store
    paras = "\n\n".join(f"Paragraph {i} discusses provision number {i} in detail here." for i in range(80))
    md = f"# Long Section\n\n{paras}\n"
    doc = parse_markdown_text(md, "long.md")
    chunks = chunk_document(doc, child_tokens=100, parent_tokens=300)
    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids)), "chunk IDs must be unique"
    # every child's parent text must actually contain the child text
    for c in chunks:
        assert c.text[:40] in c.parent_text or c.text.split()[0] in c.parent_text


def test_fixed_baseline_exists():
    doc = parse_markdown_text(MD, "t.md")
    chunks = fixed_size_chunks(doc)
    assert chunks
