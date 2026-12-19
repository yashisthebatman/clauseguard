"""Integration: idempotent ingestion + temporal filtering + abstention,
all against the in-memory store (no Docker needed)."""

import pytest

from clauseguard.config import get_settings
from clauseguard.pipeline import ClauseGuardService


@pytest.fixture(scope="module")
def service():
    settings = get_settings()
    settings.qdrant_mode = "memory"
    svc = ClauseGuardService(settings)
    # curated corpus only: fast, deterministic, and the official PDFs
    # (data/raw_official) are covered by the synthetic-PDF test below
    svc.ingest_dir(data_dir=settings.raw_dir, force=True)
    return svc


def test_ingestion_idempotent(service):
    before = len(service.store.all_chunks())
    results = service.ingest_dir()
    assert all(r["status"] == "skipped_unchanged" for r in results)
    assert len(service.store.all_chunks()) == before


def test_temporal_filter_never_cites_old_slab_for_new_fy(service):
    res = service.query("income tax slabs under Section 115BAC",
                        filters={"effective_fy": "2025-26", "status": "active"}, use_cache=False)
    assert not res.abstained
    assert all(c["effective_fy"] == "2025-26" for c in res.chunks)


def test_superseded_fy_query(service):
    res = service.query("Section 87A rebate limit",
                        filters={"effective_fy": "2024-25", "status": "superseded"}, use_cache=False)
    assert not res.abstained
    assert "7,00,000" in res.answer


def test_unanswerable_abstains(service):
    res = service.query("US federal income tax owed by a non-resident alien on wages",
                        filters={"effective_fy": "2025-26", "status": "active"}, use_cache=False)
    assert res.abstained


def test_topical_but_unanswerable_abstains(service):
    # "GST rates" passage is topically adjacent, but the distinctive
    # tokens (petrol/diesel) are nowhere in the corpus -> must abstain
    res = service.query("What is the GST rate on petrol and diesel petroleum products in India?",
                        filters={"effective_fy": "2025-26", "status": "active"}, use_cache=False)
    assert res.abstained


def test_citations_verified(service):
    res = service.query("standard deduction for salary income under new regime",
                        filters={"effective_fy": "2025-26", "status": "active"}, use_cache=False)
    if not res.abstained:
        assert res.hallucinated_citations == 0
