"""Chunk storage: Qdrant (server or in-memory mode) with dense + sparse vectors.

One interface, two backends:
- ``QdrantChunkStore`` talks to a real Qdrant server (native hybrid search).
- The same class also works with ``location=":memory:"`` when no server is
  reachable, so the whole system runs offline / in CI with zero infra.
"""

import math
from typing import Any

from clauseguard.embeddings import cosine, tokenize
from clauseguard.ingestion.chunker import Chunk


def matches_filters(chunk: Chunk, filters: dict[str, Any] | None) -> bool:
    if not filters:
        return True
    for key, expected in filters.items():
        if expected in (None, "", "all"):
            continue
        actual = getattr(chunk, key, None)
        if isinstance(expected, (list, tuple, set)):
            if actual not in expected:
                return False
        elif actual != expected:
            return False
    return True


class MemoryChunkStore:
    """In-process store used for :memory: mode and unit tests."""

    def __init__(self):
        self._chunks: dict[str, Chunk] = {}

    def upsert(self, chunks: list[Chunk]) -> None:
        for c in chunks:
            self._chunks[c.chunk_id] = c

    def delete_by_doc(self, doc_id: str) -> None:
        self._chunks = {k: v for k, v in self._chunks.items() if v.doc_id != doc_id}

    def all_chunks(self, filters: dict[str, Any] | None = None) -> list[Chunk]:
        return [c for c in self._chunks.values() if matches_filters(c, filters)]

    def clear(self) -> None:
        self._chunks.clear()

    def count(self) -> int:
        return len(self._chunks)

    def search_dense(self, query_vec: list[float], filters=None, limit: int = 30) -> list[tuple[Chunk, float]]:
        scored = [(c, cosine(query_vec, c.embedding)) for c in self.all_chunks(filters) if c.embedding]
        scored.sort(key=lambda x: -x[1])
        return scored[:limit]


class QdrantChunkStore:
    def __init__(self, url: str, collection: str, dim: int, memory: bool = False):
        from qdrant_client import QdrantClient

        self._client = QdrantClient(location=":memory:") if memory else QdrantClient(url=url)
        self.collection = collection
        self.dim = dim
        self.memory = memory
        self._ensure_collection()

    def _ensure_collection(self) -> None:
        from qdrant_client import models

        names = {c.name for c in self._client.get_collections().collections}
        if self.collection in names:
            return
        self._client.create_collection(
            collection_name=self.collection,
            vectors_config={
                "dense": models.VectorParams(size=self.dim, distance=models.Distance.COSINE),
            },
            sparse_vectors_config={
                "bm25": models.SparseVectorParams(index=models.SparseIndexParams(on_disk=False)),
            },
        )

    @staticmethod
    def _sparse(tokens: list[str]) -> Any:
        from qdrant_client import models

        weights: dict[int, float] = {}
        for t in tokens:
            idx = abs(hash(t)) % 1_000_000
            weights[idx] = weights.get(idx, 0.0) + 1.0
        indices = sorted(weights)
        return models.SparseVector(indices=indices, values=[weights[i] for i in indices])

    @staticmethod
    def _filter(filters: dict[str, Any] | None) -> Any:
        from qdrant_client import models

        if not filters:
            return None
        conds = []
        for key, val in filters.items():
            if val in (None, "", "all"):
                continue
            conds.append(models.FieldCondition(key=key, match=models.MatchValue(value=val)))
        return models.Filter(must=conds) if conds else None

    def upsert(self, chunks: list[Chunk]) -> None:
        from qdrant_client import models

        points = []
        for i, c in enumerate(chunks):
            tokens = tokenize(c.text)
            weights: dict[int, float] = {}
            for t in tokens:
                idx = abs(hash(t)) % 1_000_000
                weights[idx] = weights.get(idx, 0.0) + (1.0 + math.log(len(tokens) + 1))
            indices = sorted(weights)
            points.append(models.PointStruct(
                id=abs(hash(c.chunk_id)) % (2**63),
                vector={"dense": c.embedding,
                        "bm25": models.SparseVector(indices=indices,
                                                     values=[weights[i] for i in indices])},
                payload={**c.payload(), "text": c.text, "parent_text": c.parent_text},
            ))
            _ = i
        if points:
            self._client.upsert(collection_name=self.collection, points=points)

    def delete_by_doc(self, doc_id: str) -> None:
        from qdrant_client import models

        self._client.delete(
            collection_name=self.collection,
            points_selector=models.FilterSelector(
                filter=models.Filter(must=[
                    models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))])))

    def all_chunks(self, filters: dict[str, Any] | None = None) -> list[Chunk]:

        out: list[Chunk] = []
        offset = None
        while True:
            points, offset = self._client.scroll(
                collection_name=self.collection, scroll_filter=self._filter(filters),
                limit=256, offset=offset, with_payload=True, with_vectors=False)
            for p in points:
                pl = p.payload or {}
                out.append(Chunk(
                    chunk_id=pl.get("chunk_id", str(p.id)), parent_id=pl.get("parent_id", ""),
                    text=pl.get("text", ""), doc_id=pl.get("doc_id", ""),
                    source_file=pl.get("source_file", ""), page_number=int(pl.get("page_number", 1)),
                    section_ref=pl.get("section_ref", ""), effective_fy=pl.get("effective_fy", ""),
                    doc_type=pl.get("doc_type", ""), status=pl.get("status", ""),
                    chunk_type=pl.get("chunk_type", "text"),
                    content_hash=pl.get("content_hash", ""), parent_text=pl.get("parent_text", "")))
            if offset is None:
                break
        return out

    def search_dense(self, query_vec: list[float], filters=None, limit: int = 30) -> list[tuple[Chunk, float]]:
        res = self._client.query_points(
            collection_name=self.collection, query=query_vec, using="dense",
            query_filter=self._filter(filters), limit=limit).points
        return [(self._to_chunk(p), float(p.score)) for p in res]

    def search_sparse(self, query_tokens: list[str], filters=None, limit: int = 30,
                      idf: dict[str, float] | None = None) -> list[tuple[Chunk, float]]:
        from qdrant_client import models

        weights: dict[int, float] = {}
        for t in query_tokens:
            idx = abs(hash(t)) % 1_000_000
            weights[idx] = weights.get(idx, 0.0) + (idf.get(t, 1.0) if idf else 1.0)
        indices = sorted(weights)
        sparse = models.SparseVector(indices=indices, values=[weights[i] for i in indices])
        res = self._client.query_points(
            collection_name=self.collection, query=sparse, using="bm25",
            query_filter=self._filter(filters), limit=limit).points
        return [(self._to_chunk(p), float(p.score)) for p in res]

    def search_hybrid_rrf(self, query_vec, query_tokens, filters=None, limit: int = 30,
                          idf: dict[str, float] | None = None) -> list[tuple[Chunk, float]]:
        """Native Qdrant hybrid: dense + sparse prefetches fused with RRF."""
        from qdrant_client import models

        weights: dict[int, float] = {}
        for t in query_tokens:
            idx = abs(hash(t)) % 1_000_000
            weights[idx] = weights.get(idx, 0.0) + (idf.get(t, 1.0) if idf else 1.0)
        indices = sorted(weights)
        sparse = models.SparseVector(indices=indices, values=[weights[i] for i in indices])
        flt = self._filter(filters)
        res = self._client.query_points(
            collection_name=self.collection,
            prefetch=[
                models.Prefetch(query=query_vec, using="dense", filter=flt, limit=limit),
                models.Prefetch(query=sparse, using="bm25", filter=flt, limit=limit),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=limit, with_payload=True).points
        return [(self._to_chunk(p), float(p.score)) for p in res]

    @staticmethod
    def _to_chunk(point: Any) -> Chunk:
        pl = point.payload or {}
        return Chunk(
            chunk_id=pl.get("chunk_id", str(point.id)), parent_id=pl.get("parent_id", ""),
            text=pl.get("text", ""), doc_id=pl.get("doc_id", ""),
            source_file=pl.get("source_file", ""), page_number=int(pl.get("page_number", 1)),
            section_ref=pl.get("section_ref", ""), effective_fy=pl.get("effective_fy", ""),
            doc_type=pl.get("doc_type", ""), status=pl.get("status", ""),
            chunk_type=pl.get("chunk_type", "text"),
            content_hash=pl.get("content_hash", ""), parent_text=pl.get("parent_text", ""))


def build_store(settings) -> Any:
    """auto: try server, fall back to in-memory Qdrant (same API)."""
    mode = settings.qdrant_mode.lower()
    if mode == "memory":
        return QdrantChunkStore("", settings.collection_name, settings.embedding_dim, memory=True)
    try:
        return QdrantChunkStore(settings.qdrant_url, settings.collection_name,
                                settings.embedding_dim, memory=False)
    except Exception:
        if mode == "server":
            raise
        return QdrantChunkStore("", settings.collection_name, settings.embedding_dim, memory=True)
