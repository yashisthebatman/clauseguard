import json

from clauseguard.config import PROJECT_ROOT
from clauseguard.ingestion.cleaning import clean_markdown
from clauseguard.ingestion.parser import parse_file

MESSY = """<!-- page: 1 -->
MINISTRY OF FINANCE — Official Gazette
This assessee is liable under the provi-
sions of the Act as ratifi-
cation proceeds.
1
<!-- page: 2 -->
MINISTRY OF FINANCE — Official Gazette
Body text on page two about assessee liability.
2
<!-- page: 3 -->
MINISTRY OF FINANCE — Official Gazette
Body text on page three.
3
"""


def test_running_headers_and_page_numbers_removed():
    cleaned, report = clean_markdown(MESSY)
    assert "MINISTRY OF FINANCE" not in cleaned
    assert report.header_footer_lines_removed >= 3
    assert report.page_number_lines_removed >= 3
    assert "Body text on page two" in cleaned


def test_hyphenation_joined():
    cleaned, report = clean_markdown(MESSY)
    assert "provisions" in cleaned
    assert "ratification" in cleaned
    assert report.hyphen_joins >= 2


def test_tables_never_removed():
    md = MESSY + "\n| A | B |\n|---|---|\n| 1 | 2 |\n"
    cleaned, _ = clean_markdown(md)
    assert "| 1 | 2 |" in cleaned


def test_sidecar_metadata_overrides_defaults(tmp_path):
    doc_md = tmp_path / "notice.md"
    doc_md.write_text("# Section 9\n\nSome official text about rates.\n", encoding="utf-8")
    (tmp_path / "notice.md.meta.json").write_text(json.dumps({
        "doc_id": "notif-9-2025", "effective_fy": "2026-27",
        "doc_type": "notification", "status": "active"}), encoding="utf-8")
    doc = parse_file(doc_md)
    assert doc.metadata["effective_fy"] == "2026-27"
    assert doc.metadata["doc_id"] == "notif-9-2025"
    assert "cleaning" in doc.metadata


def test_official_pdf_sidecar_and_cleaning(tmp_path):
    """Synthetic 2-page gazette PDF: sidecar metadata + header/page-number
    cleaning + chunking, mirroring scripts/fetch_official.py output."""
    fitz = __import__("fitz")
    pdf_path = tmp_path / "official-notice.pdf"
    doc = fitz.open()
    for i, body in enumerate([
        "Notification rates are revised for goods and services.",
        "The merit rate applies to essential goods from the appointed date.",
    ], start=1):
        page = doc.new_page()
        page.insert_text((72, 72), "OFFICIAL GAZETTE — GOVERNMENT PRINTING", fontsize=9)
        page.insert_text((72, 110), body, fontsize=11)
        page.insert_text((300, 780), str(i), fontsize=10)
    doc.save(str(pdf_path))
    doc.close()
    (tmp_path / "official-notice.pdf.meta.json").write_text(json.dumps({
        "doc_id": "official-notice", "effective_fy": "2025-26",
        "doc_type": "notification", "status": "active",
        "publisher": "GST Council Secretariat"}), encoding="utf-8")

    from clauseguard.ingestion.chunker import chunk_document

    parsed = parse_file(pdf_path)
    assert "OFFICIAL GAZETTE" not in parsed.markdown
    chunks = chunk_document(parsed)
    assert chunks
    assert chunks[0].effective_fy == "2025-26"
    assert chunks[0].doc_type == "notification"
    assert chunks[0].doc_id == "official-notice"


def test_sources_manifest_is_official_gov():
    import yaml

    manifest = yaml.safe_load((PROJECT_ROOT / "data" / "sources.yaml").read_text(encoding="utf-8"))
    assert len(manifest["sources"]) >= 4
    for s in manifest["sources"]:
        assert s["url"].startswith("https://"), s["id"]
        assert ".gov.in" in s["url"], f"{s['id']} not a .gov.in source: {s['url']}"
        for key in ("id", "title", "publisher", "filename", "doc_type", "effective_fy", "status"):
            assert s[key], f"{s['id']} missing {key}"
