from clauseguard.generation.synthesizer import StubProvider, is_abstention
from clauseguard.generation.verifier import verify_citations
from clauseguard.ingestion.chunker import Chunk
from clauseguard.retrieval.hybrid import RetrievedChunk


def _rc(text="The standard deduction is 75000 rupees for salary income.", section="Standard Deduction"):
    c = Chunk(chunk_id="1", parent_id="p1", text=text, doc_id="d1", source_file="fa.md",
              page_number=6, section_ref=section, effective_fy="2025-26",
              doc_type="finance_act", status="active", chunk_type="text",
              content_hash="x", parent_text=text)
    return RetrievedChunk(chunk=c, expanded_text=text)


def test_verifier_accepts_real_citation():
    ans = "Deduction is 75000. [fa.md | Standard Deduction | p.6]"
    res = verify_citations(ans, [_rc()])
    assert res.citation_accuracy == 1.0
    assert res.hallucinated_count == 0


def test_verifier_strips_hallucinated_citation():
    ans = "Crypto taxed at 30%. [invented.md | Section 115BBH | p.9]"
    res = verify_citations(ans, [_rc()])
    assert res.hallucinated_count == 1
    assert "invented.md" not in res.answer


def test_stub_abstains_without_evidence():
    provider = StubProvider()
    msgs = [{"role": "system", "content": ""},
            {"role": "user", "content": '<context id="1" source="fa.md" section="Standard Deduction" page="6">\nThe standard deduction is 75000.\n</context>\n\nQuestion: GST rate on petrol?\n\nAnswer with inline citations, or abstain explicitly.'}]
    answer, _, _ = provider.complete(msgs)
    assert is_abstention(answer)


def test_stub_cites_relevant_passage():
    provider = StubProvider()
    msgs = [{"role": "system", "content": ""},
            {"role": "user", "content": '<context id="1" source="fa.md" section="Standard Deduction" page="6">\nThe standard deduction for salary income is 75000 under the new regime.\n</context>\n\nQuestion: What is the standard deduction for salary income?\n\nAnswer with inline citations, or abstain explicitly.'}]
    answer, _, _ = provider.complete(msgs)
    assert "[fa.md | Standard Deduction | p.6]" in answer
    assert not is_abstention(answer)
