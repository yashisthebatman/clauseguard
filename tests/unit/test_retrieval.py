from clauseguard.retrieval.cache import MemoryCache, cache_key
from clauseguard.retrieval.hybrid import BM25Index, rrf_fuse
from clauseguard.retrieval.reranker import lexical_score


def test_rrf_fusion():
    scores = rrf_fuse([["a", "b", "c"], ["b", "a", "d"]])
    assert scores["a"] > scores["c"]
    assert scores["b"] > scores["d"]


def test_bm25_exact_section_wins():
    from clauseguard.ingestion.chunker import Chunk

    def mk(cid, text, section):
        return Chunk(chunk_id=cid, parent_id=cid, text=text, doc_id="d", source_file="f.md",
                     page_number=1, section_ref=section, effective_fy="2025-26",
                     doc_type="finance_act", status="active", chunk_type="text",
                     content_hash="x", parent_text=text)

    chunks = [
        mk("1", "Section 115BAC new regime slabs for individuals and HUF taxpayers.", "Section 115BAC"),
        mk("2", "Section 80C deduction for investments up to one and a half lakhs.", "Section 80C"),
        mk("3", "General discussion of tax planning for salaried individuals.", "Planning"),
    ]
    idx = BM25Index(chunks)
    hits = idx.search("Section 115BAC slabs")
    assert hits and hits[0][0].chunk_id == "1"


def test_lexical_score_section_bonus():
    s = lexical_score("Section 234E late fee", "Section 234E provides a fee of 200 per day.")
    assert s > 0.5


def test_cache_key_scoped_by_fy():
    a = cache_key("slabs?", {"effective_fy": "2025-26", "status": "active"})
    b = cache_key("slabs?", {"effective_fy": "2024-25", "status": "active"})
    assert a != b
    cache = MemoryCache(ttl_seconds=60)
    cache.set(a, "answer-25")
    assert cache.get(a) == "answer-25"
    assert cache.get(b) is None
