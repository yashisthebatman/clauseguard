"""Hybrid retrieval: dense + BM25 sparse fused with Reciprocal Rank Fusion,
hard temporal metadata filters, then parent-child expansion.

Exact statutory recall (``Section 115BAC``, ``Rule 36(4)``) is why sparse
search exists here: dense embeddings blur rare tokens, BM25 nails them.
"""

import math
import re
from collections import Counter
from dataclasses import dataclass

from clauseguard.embeddings import Embedder, tokenize
from clauseguard.ingestion.chunker import Chunk
from clauseguard.telemetry.tracing import get_tracer

tracer = get_tracer("clauseguard.retrieval")

_SECTION_TOKEN = re.compile(r"(?:section|rule|notification|clause|article)\s*([0-9a-z()]+(?:\([0-9a-z]+\))?)", re.IGNORECASE)


@dataclass
class RetrievedChunk:
    chunk: Chunk
    dense_score: float = 0.0
    bm25_score: float = 0.0
    rrf_score: float = 0.0
    rerank_score: float = 0.0
    expanded_text: str = ""  # parent text when expansion is on, else child text


def rrf_fuse(rankings: list[list[str]], k: int = 60) -> dict[str, float]:
    """Reciprocal Rank Fusion over ranked id lists."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank + 1)
    return scores


class BM25Index:
    """Okapi BM25 over the chunk corpus (used directly in memory mode and
    to supply IDF weights for Qdrant-native sparse search)."""

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs: dict[str, list[str]] = {c.chunk_id: tokenize(c.text) for c in chunks}
        self.by_id = {c.chunk_id: c for c in chunks}
        self.avg_len = (sum(len(d) for d in self.docs.values()) / len(self.docs)) if self.docs else 1.0
        n = max(1, len(self.docs))
        df: Counter = Counter()
        for toks in self.docs.values():
            df.update(set(toks))
        self.idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}
        self._tf: dict[str, Counter] = {cid: Counter(toks) for cid, toks in self.docs.items()}

    def search(self, query: str, candidate_ids: set[str] | None = None, limit: int = 30) -> list[tuple[Chunk, float]]:
        qtoks = tokenize(query)
        scored: list[tuple[Chunk, float]] = []
        for cid, toks in self.docs.items():
            if candidate_ids is not None and cid not in candidate_ids:
                continue
            tf = self._tf[cid]
            dl = len(toks)
            score = 0.0
            for t in qtoks:
                f = tf.get(t, 0)
                if not f:
                    continue
                idf = self.idf.get(t, 0.0)
                denom = f + self.k1 * (1 - self.b + self.b * dl / self.avg_len)
                score += idf * (f * (self.k1 + 1)) / denom
            # exact section-number phrase bonus: "115bac" / "80ccd(1b)" must win
            if score > 0:
                lq, lc = query.lower(), self.by_id[cid].text.lower()
                for m in _SECTION_TOKEN.finditer(query):
                    if m.group(1).lower() in lc:
                        score += 5.0
                if lq.strip() and lq.strip() in lc:
                    score += 2.0
            if score > 0:
                scored.append((self.by_id[cid], score))
        scored.sort(key=lambda x: -x[1])
        return scored[:limit]


@dataclass
class HybridRetriever:
    store: object
    embedder: Embedder
    bm25: BM25Index | None = None
    _bm25_dirty: bool = True

    def refresh_bm25(self) -> None:
        chunks = self.store.all_chunks()  # type: ignore[attr-defined]
        self.bm25 = BM25Index(chunks)
        self._bm25_dirty = False

    def retrieve(self, query: str, filters: dict | None = None, top_k: int = 30,
                 use_hybrid: bool = True, expand_parents: bool = True) -> list[RetrievedChunk]:
        with tracer.start_as_current_span("retrieval.hybrid") as span:
            span.set_attribute("query", query[:200])
            qvec = self.embedder.embed([query])[0]
            qtoks = tokenize(query)

            if hasattr(self.store, "search_hybrid_rrf") and use_hybrid:
                if self._bm25_dirty or self.bm25 is None:
                    self.refresh_bm25()
                idf = self.bm25.idf if self.bm25 else None
                fused = self.store.search_hybrid_rrf(  # type: ignore[attr-defined]
                    qvec, qtoks, filters=filters, limit=top_k, idf=idf)
                # populate per-leg scores for the inspector (transparency):
                # RRF alone hides how each retriever voted
                dense_scores = {c.chunk_id: s for c, s in
                                self.store.search_dense(qvec, filters=filters, limit=top_k)}  # type: ignore[attr-defined]
                sparse_scores = {c.chunk_id: s for c, s in
                                 self.store.search_sparse(qtoks, filters=filters, limit=top_k, idf=idf)}  # type: ignore[attr-defined]
                out = [RetrievedChunk(
                    chunk=c, rrf_score=s,
                    dense_score=dense_scores.get(c.chunk_id, 0.0),
                    bm25_score=sparse_scores.get(c.chunk_id, 0.0),
                    expanded_text=c.parent_text or c.text)
                    for c, s in fused]
                if not expand_parents:
                    for r in out:
                        r.expanded_text = r.chunk.text
                return out

            # memory / dense-only path (ablation-friendly)
            allowed = None
            if self.bm25 is None or self._bm25_dirty:
                self.refresh_bm25()
            if filters and self.bm25:
                from clauseguard.ingestion.store import matches_filters

                allowed = {c.chunk_id for c in self.bm25.by_id.values() if matches_filters(c, filters)}

            dense_hits = self.store.search_dense(qvec, filters=filters, limit=top_k)  # type: ignore[attr-defined]
            dense_scores = {c.chunk_id: s for c, s in dense_hits}
            by_id = {c.chunk_id: c for c, _ in dense_hits}

            bm25_hits: list[tuple[Chunk, float]] = []
            if use_hybrid and self.bm25:
                bm25_hits = self.bm25.search(query, candidate_ids=allowed, limit=top_k)
            bm25_scores = {c.chunk_id: s for c, s in bm25_hits}
            for c, _ in bm25_hits:
                by_id.setdefault(c.chunk_id, c)
            if allowed is not None:
                by_id = {k: v for k, v in by_id.items() if k in allowed}

            rankings = [[c.chunk_id for c, _ in dense_hits]]
            if use_hybrid:
                rankings.append([c.chunk_id for c, _ in bm25_hits])
            fused_scores = rrf_fuse(rankings)

            out: list[RetrievedChunk] = []
            for cid, rrf in sorted(fused_scores.items(), key=lambda x: -x[1])[:top_k]:
                c = by_id[cid]
                out.append(RetrievedChunk(
                    chunk=c, dense_score=dense_scores.get(cid, 0.0),
                    bm25_score=bm25_scores.get(cid, 0.0), rrf_score=rrf,
                    expanded_text=(c.parent_text or c.text) if expand_parents else c.text))
            return out

    def expand_parents(self, items: list[RetrievedChunk]) -> list[RetrievedChunk]:
        """Deduplicate parent chunks while keeping the best child score each."""
        seen: dict[str, RetrievedChunk] = {}
        for r in items:
            key = r.chunk.parent_id or r.chunk.chunk_id
            if key not in seen:
                seen[key] = r
        return list(seen.values())
