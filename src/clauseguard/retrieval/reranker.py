"""Cross-encoder reranking with a lexical fallback scorer.

The lexical scorer is not a toy: it combines query-term coverage, exact
section-number matches, phrase overlap and BM25 — the signals that matter
most for statutory text — and normalises to [0, 1].
"""

import math
import re
from typing import Protocol

from clauseguard.embeddings import content_tokens, tokenize
from clauseguard.retrieval.hybrid import RetrievedChunk

_SECTION = re.compile(r"(?:section|rule|notification|clause|article)\s*([0-9a-z()]+(?:\([0-9a-z]+\))?)", re.IGNORECASE)


class Reranker(Protocol):
    def rerank(self, query: str, items: list[RetrievedChunk], top_k: int = 5) -> list[RetrievedChunk]: ...


def idf_weighted_coverage(query: str, text: str, idf: dict[str, float] | None) -> float:
    """Fraction of the query's discriminating weight actually present in text.

    Tokens absent from the whole corpus (e.g. "petrol", "diesel") get the
    maximum IDF: they are exactly the words a topical-but-wrong passage
    cannot satisfy, so their absence correctly tanks the score.
    """
    qtoks = content_tokens(query) or set(tokenize(query))
    if not qtoks:
        return 0.0
    tset = content_tokens(text)
    max_idf = max(idf.values()) if idf else 1.0

    def w(t: str) -> float:
        return (idf or {}).get(t, max_idf)

    total = sum(w(t) for t in qtoks)
    covered = sum(w(t) for t in qtoks if t in tset)
    return covered / total if total else 0.0


def lexical_score(query: str, text: str, bm25: float = 0.0) -> float:
    qtoks = content_tokens(query) or set(tokenize(query))
    if not qtoks:
        return 0.0
    tset = content_tokens(text)
    coverage = sum(1 for t in qtoks if t in tset) / max(1, len(qtoks))
    low_q, low_t = query.lower(), text.lower()
    phrase = 1.0 if low_q.strip() in low_t else 0.0
    section_bonus = 0.0
    for m in _SECTION.finditer(query):
        if m.group(0).lower() in low_t or m.group(1).lower() in low_t:
            section_bonus = 1.0
    headline = 0.45 * coverage + 0.20 * phrase + 0.25 * section_bonus
    bm25_part = 0.10 * (1.0 - math.exp(-bm25 / 8.0)) if bm25 else 0.0
    return max(0.0, min(1.0, headline + bm25_part))


class LexicalReranker:
    def rerank(self, query: str, items: list[RetrievedChunk], top_k: int = 5) -> list[RetrievedChunk]:
        for it in items:
            it.rerank_score = lexical_score(query, it.expanded_text or it.chunk.text, it.bm25_score)
        return sorted(items, key=lambda x: -x.rerank_score)[:top_k]


class CrossEncoderReranker:
    def __init__(self, model: str = "BAAI/bge-reranker-v2-m3"):
        from sentence_transformers import CrossEncoder  # lazy

        self._model = CrossEncoder(model)

    def rerank(self, query: str, items: list[RetrievedChunk], top_k: int = 5) -> list[RetrievedChunk]:
        if not items:
            return []
        # score the child chunk (the indexed unit) — scoring the 1,200-token
        # parent dilutes cross-encoder relevance on long passages
        pairs = [[query, it.chunk.text] for it in items]
        scores = self._model.predict(pairs)
        for it, s in zip(items, scores):
            it.rerank_score = float(s)
        return sorted(items, key=lambda x: -x.rerank_score)[:top_k]


class FastEmbedReranker:
    """ONNX cross-encoder via fastembed (e.g. BAAI/bge-reranker-base)."""

    def __init__(self, model: str = "BAAI/bge-reranker-base"):
        try:  # fastembed >= 0.8 moved the class
            from fastembed.rerank.cross_encoder import TextCrossEncoder
        except ImportError:  # pragma: no cover - older fastembed
            from fastembed import TextCrossEncoder  # type: ignore[attr-defined]

        self._model = TextCrossEncoder(model_name=model)

    def rerank(self, query: str, items: list[RetrievedChunk], top_k: int = 5) -> list[RetrievedChunk]:
        if not items:
            return []
        # child text, not parent: cross-encoders lose precision on long docs
        docs = [it.chunk.text for it in items]
        scores = [0.0] * len(items)
        for pos, hit in enumerate(self._model.rerank(query, docs)):
            if isinstance(hit, (tuple, list)) and len(hit) >= 2:
                idx, score = int(hit[0]), float(hit[1])
            elif hasattr(hit, "score"):
                idx, score = int(getattr(hit, "index", pos)), float(hit.score)  # type: ignore[attr-defined]
            else:
                idx, score = pos, float(hit)  # type: ignore[arg-type]
            if 0 <= idx < len(scores):
                scores[idx] = score
        for it, s in zip(items, scores):
            it.rerank_score = float(s)
        return sorted(items, key=lambda x: -x.rerank_score)[:top_k]


def build_reranker(kind: str, model: str) -> Reranker:
    if kind == "cross-encoder":
        try:
            return CrossEncoderReranker(model)
        except Exception:  # noqa: BLE001
            return LexicalReranker()
    if kind == "fastembed":
        try:
            return FastEmbedReranker(model)
        except Exception:  # noqa: BLE001
            return LexicalReranker()
    return LexicalReranker()
