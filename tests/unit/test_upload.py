"""User-upload flow: validation, persistence, indexing, deletion.

Uses an isolated Settings (tmp data dir + in-memory Qdrant) so tests never
touch the real corpus.
"""

import pytest

from clauseguard.config import Settings
from clauseguard.pipeline import ClauseGuardService


@pytest.fixture()
def svc(tmp_path):
    settings = Settings(data_dir=tmp_path, qdrant_mode="memory")
    return ClauseGuardService(settings)


MD = b"# My Notice\n\nThe threshold for service providers is 2000000 rupees turnover.\n"


def test_upload_indexes_and_is_queryable(svc):
    result = svc.upload_document(MD, "my-notice.md", effective_fy="2025-26")
    assert result["chunks"] >= 1
    assert result["doc_id"].startswith("upload-")
    assert svc.list_uploads(), "upload sidecar must persist"
    res = svc.query("threshold for service providers turnover",
                    filters={"effective_fy": "2025-26", "doc_type": "manual", "status": "active"},
                    use_cache=False)
    assert not res.abstained
    assert res.chunks and res.chunks[0]["doc_id"] == result["doc_id"]


def test_upload_rejects_bad_extension(svc):
    with pytest.raises(ValueError, match="Unsupported"):
        svc.upload_document(b"MZ\x90\x00 binary", "malware.exe")


def test_upload_rejects_empty(svc):
    with pytest.raises(ValueError, match="empty"):
        svc.upload_document(b"", "empty.md")


def test_upload_rejects_traversal_filename(svc, tmp_path):
    result = svc.upload_document(MD, "../../etc/passwd.md")
    # stored inside upload dir only, sanitized name
    stored = svc.settings.upload_dir / result["filename"]
    assert stored.exists()
    assert stored.parent == svc.settings.upload_dir


def test_delete_removes_vectors_and_files(svc):
    result = svc.upload_document(MD, "to-delete.md")
    svc.delete_document(result["doc_id"])
    assert not svc.list_uploads()
    assert all(c.doc_id != result["doc_id"] for c in svc.store.all_chunks())
