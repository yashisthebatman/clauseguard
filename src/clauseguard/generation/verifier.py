"""Post-generation citation verification.

Parses every ``[source | section | p.X]`` citation and checks it against the
chunks that were actually retrieved. Hallucinated citations are flagged and
can be stripped before the answer reaches the user.
"""

import re
from dataclasses import dataclass

from clauseguard.retrieval.hybrid import RetrievedChunk

CITATION_RE = re.compile(r"\[([^\]|]+)\|\s*([^\]|]+?)\s*\|\s*p\.?\s*(\d+)\s*\]")


@dataclass
class Citation:
    source_file: str
    section_ref: str
    page_number: int
    raw: str
    verified: bool


@dataclass
class VerificationResult:
    answer: str  # answer with unverified citations stripped
    citations: list[Citation]
    citation_accuracy: float  # verified / total (1.0 when no citations)
    hallucinated_count: int


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def verify_citations(answer: str, chunks: list[RetrievedChunk], strip_hallucinated: bool = True) -> VerificationResult:
    valid_triples = {
        (_norm(rc.chunk.source_file), _norm(rc.chunk.section_ref), rc.chunk.page_number)
        for rc in chunks
    }
    # also accept page-insensitive section matches (LLM may miscount pages)
    valid_pairs = {(s, sec) for s, sec, _ in valid_triples}

    citations: list[Citation] = []

    def repl(m: re.Match) -> str:
        src, sec, page = _norm(m.group(1)), _norm(m.group(2)), int(m.group(3))
        verified = (src, sec, page) in valid_triples or (src, sec) in valid_pairs
        citations.append(Citation(source_file=m.group(1).strip(), section_ref=m.group(2).strip(),
                                  page_number=page, raw=m.group(0), verified=verified))
        return m.group(0) if verified or not strip_hallucinated else ""

    cleaned = CITATION_RE.sub(repl, answer)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned).strip()
    total = len(citations)
    verified_n = sum(1 for c in citations if c.verified)
    return VerificationResult(
        answer=cleaned,
        citations=citations,
        citation_accuracy=(verified_n / total) if total else 1.0,
        hallucinated_count=total - verified_n,
    )
