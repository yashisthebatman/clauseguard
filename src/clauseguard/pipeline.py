"""End-to-end query pipeline: cache -> hybrid retrieve -> rerank ->
confidence gate (forced abstention) -> parent expansion -> generate ->
citation verification. Every stage is timed and traced.
"""

import json
import time
from collections.abc import Iterator
from dataclasses import dataclass, field

from clauseguard.config import Settings, get_settings
from clauseguard.embeddings import build_embedder
from clauseguard.generation.synthesizer import Synthesizer, build_provider
from clauseguard.generation.verifier import verify_citations
from clauseguard.ingestion.store import build_store
from clauseguard.retrieval.cache import build_cache, cache_key
from clauseguard.retrieval.hybrid import HybridRetriever
from clauseguard.retrieval.reranker import build_reranker, idf_weighted_coverage
from clauseguard.telemetry.tracing import get_logger, get_tracer, metrics

log = get_logger("clauseguard.pipeline")
tracer = get_tracer("clauseguard.pipeline")

MISSING_INFO = ("No sufficiently relevant passage was retrieved for the requested "
                "financial year / document scope. Lower the rerank confidence "
                "threshold or check the FY/status filters if you expected a hit.")


@dataclass
class PipelineResult:
    query: str
    answer: str
    abstained: bool
    confidence: float
    citations: list = field(default_factory=list)
    chunks: list = field(default_factory=list)  # inspector dicts
    hallucinated_citations: int = 0
    citation_accuracy: float = 1.0
    cache_hit: bool = False
    provider: str = "stub"
    model: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    stage_latency_ms: dict = field(default_factory=dict)
    filters: dict = field(default_factory=dict)


def normalize_filters(filters: dict | None) -> dict:
    f = dict(filters or {})
    explicit_all_status = f.get("status") == "all"
    for k in ("effective_fy", "doc_type", "status"):
        if f.get(k) in (None, "", "all"):
            f.pop(k, None)
    # correctness default: never silently cite superseded amendments,
    # unless the caller explicitly asked for status="all" (e.g. temporal diff)
    if not explicit_all_status:
        f.setdefault("status", "active")
    return f


class ClauseGuardService:
    def __init__(self, settings: Settings | None = None, store=None, embedder=None,
                 retriever=None, reranker=None, synthesizer=None, cache=None):
        self.settings = settings or get_settings()
        s = self.settings
        self.embedder = embedder or build_embedder(s.embedder, s.embedding_model, s.embedding_dim)
        self.store = store or build_store(s)
        self.retriever = retriever or HybridRetriever(self.store, self.embedder)
        self.reranker = reranker or build_reranker(s.reranker, s.rerank_model)
        self.synthesizer = synthesizer or Synthesizer(build_provider(s))
        self.cache = cache or build_cache(s)

    # -- ingestion ---------------------------------------------------------
    def ingest_dir(self, data_dir=None, force: bool = False) -> list[dict]:
        from clauseguard.ingestion.indexer import Indexer

        indexer = Indexer(self.settings, store=self.store, embedder=self.embedder)
        # An on-disk manifest can outlive an ephemeral (:memory:) store;
        # an empty store always means "ingest everything", manifest or not.
        effective_force = force or not self.has_documents()
        if data_dir is not None:
            dirs = [data_dir]
        else:
            dirs = [self.settings.raw_dir]
            if self.settings.raw_official_dir.exists():
                dirs.append(self.settings.raw_official_dir)
        results = []
        for d in dirs:
            results.extend(indexer.ingest_dir(d, force=effective_force))
        self.retriever._bm25_dirty = True
        return results

    def has_documents(self) -> bool:
        try:
            return len(self.store.all_chunks()) > 0
        except Exception:
            return False

    # -- query --------------------------------------------------------------
    def _retrieve_and_rerank(self, query: str, filters: dict, timings: dict) -> list:
        t0 = time.perf_counter()
        candidates = self.retriever.retrieve(query, filters=filters,
                                             top_k=self.settings.hybrid_top_k)
        timings["retrieval_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        t0 = time.perf_counter()
        ranked = self.reranker.rerank(query, candidates, top_k=self.settings.final_top_k)
        ranked = self.retriever.expand_parents(ranked)
        timings["rerank_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        return ranked

    def _assess(self, query: str, ranked) -> tuple[float, bool]:
        """Return (display_confidence, passes_confidence_gate).

        Two independent gates: rerank score >= min_rerank_score AND
        IDF-weighted coverage >= min_coverage. A passage can be topically
        adjacent ("GST rates" for a petrol question) yet miss every
        distinctive query token; the coverage gate makes that an
        abstention instead of a confident non-answer.
        """
        if not ranked:
            return 0.0, False
        score = ranked[0].rerank_score
        bm25 = self.retriever.bm25
        passes = score >= self.settings.min_rerank_score
        display = score
        if bm25 is not None and self.settings.min_coverage > 0:
            # coverage over the union of reranked passages (what the LLM
            # actually sees) — cross-year/multi-hop questions legitimately
            # spread their tokens across passages
            union_text = "\n".join(rc.expanded_text or rc.chunk.text for rc in ranked)
            coverage = idf_weighted_coverage(query, union_text, bm25.idf)
            if coverage < self.settings.min_coverage:
                passes = False
                display = min(score, coverage)
        return display, passes

    @staticmethod
    def _inspector(ranked) -> list[dict]:
        out = []
        for rc in ranked:
            c = rc.chunk
            out.append({
                "chunk_id": c.chunk_id, "text": c.text[:1200],
                "source_file": c.source_file, "section_ref": c.section_ref,
                "page_number": c.page_number, "effective_fy": c.effective_fy,
                "doc_type": c.doc_type, "status": c.status, "chunk_type": c.chunk_type,
                "dense_score": round(rc.dense_score, 4), "bm25_score": round(rc.bm25_score, 4),
                "rrf_score": round(rc.rrf_score, 5), "rerank_score": round(rc.rerank_score, 4),
            })
        return out

    def query(self, query: str, filters: dict | None = None, use_cache: bool = True) -> PipelineResult:
        started = time.perf_counter()
        filters = normalize_filters(filters)
        timings: dict = {}
        metrics.incr("queries_total")
        with tracer.start_as_current_span("pipeline.query") as span:
            span.set_attribute("filters", json.dumps(filters))
            key = cache_key(query, filters)
            if use_cache:
                cached = self.cache.get(key)
                if cached:
                    metrics.incr("cache_hits")
                    data = json.loads(cached)
                    result = PipelineResult(query=query, cache_hit=True, filters=filters, **data)
                    result.latency_ms = round((time.perf_counter() - started) * 1000, 2)
                    return result

            ranked = self._retrieve_and_rerank(query, filters, timings)
            confidence, passes_gate = self._assess(query, ranked)

            t0 = time.perf_counter()
            if not ranked or not passes_gate:
                metrics.incr("abstentions")
                answer = ("I cannot answer from the provided sources: the retrieved passages "
                          "do not confidently address this question under the selected filters. "
                          f"Missing information: {MISSING_INFO}")
                result = PipelineResult(
                    query=query, answer=answer, abstained=True, confidence=confidence,
                    chunks=self._inspector(ranked), filters=filters,
                    provider="none", stage_latency_ms=timings)
            else:
                gen = self.synthesizer.generate(query, ranked)
                timings["generation_ms"] = gen.latency_ms
                verification = verify_citations(gen.answer, ranked)
                if gen.abstained:
                    metrics.incr("abstentions")
                result = PipelineResult(
                    query=query, answer=verification.answer, abstained=gen.abstained,
                    confidence=confidence,
                    citations=[{"source_file": c.source_file, "section_ref": c.section_ref,
                                "page_number": c.page_number, "verified": c.verified}
                               for c in verification.citations],
                    chunks=self._inspector(ranked), filters=filters,
                    hallucinated_citations=verification.hallucinated_count,
                    citation_accuracy=round(verification.citation_accuracy, 4),
                    provider=gen.provider, model=gen.model,
                    prompt_tokens=gen.prompt_tokens, completion_tokens=gen.completion_tokens,
                    stage_latency_ms=timings)
            timings["verify_ms"] = round((time.perf_counter() - t0) * 1000, 2)
            result.latency_ms = round((time.perf_counter() - started) * 1000, 2)
            metrics.record_latency(result.latency_ms)
            if use_cache and not result.abstained:
                payload = {k: v for k, v in vars(result).items()
                           if k not in ("query", "cache_hit", "latency_ms")}
                self.cache.set(key, json.dumps(payload))
            return result

    def query_stream(self, query: str, filters: dict | None = None) -> Iterator[tuple[str, PipelineResult | None]]:
        """Yield ('token', result-with-partial-answer) then ('done', final_result)."""
        started = time.perf_counter()
        filters = normalize_filters(filters)
        timings: dict = {}
        metrics.incr("queries_total")
        ranked = self._retrieve_and_rerank(query, filters, timings)
        confidence, passes_gate = self._assess(query, ranked)
        if not ranked or not passes_gate:
            metrics.incr("abstentions")
            answer = ("I cannot answer from the provided sources: the retrieved passages "
                      "do not confidently address this question under the selected filters. "
                      f"Missing information: {MISSING_INFO}")
            yield "token", PipelineResult(query=query, answer=answer, abstained=True,
                                          confidence=confidence, filters=filters)
            result = PipelineResult(query=query, answer=answer, abstained=True,
                                    confidence=confidence, chunks=self._inspector(ranked),
                                    filters=filters, provider="none", stage_latency_ms=timings)
            result.latency_ms = round((time.perf_counter() - started) * 1000, 2)
            metrics.record_latency(result.latency_ms)
            yield "done", result
            return
        accumulated = ""
        final_gen = None
        for piece, partial in self.synthesizer.stream(query, ranked):
            if piece:
                accumulated += piece
                yield "token", PipelineResult(
                    query=query, answer=accumulated, abstained=partial.abstained,
                    confidence=confidence, filters=filters)
            final_gen = partial
        verification = verify_citations(accumulated, ranked)
        if final_gen and final_gen.abstained:
            metrics.incr("abstentions")
        result = PipelineResult(
            query=query, answer=verification.answer,
            abstained=bool(final_gen and final_gen.abstained), confidence=confidence,
            citations=[{"source_file": c.source_file, "section_ref": c.section_ref,
                        "page_number": c.page_number, "verified": c.verified}
                       for c in verification.citations],
            chunks=self._inspector(ranked), filters=filters,
            hallucinated_citations=verification.hallucinated_count,
            citation_accuracy=round(verification.citation_accuracy, 4),
            provider=final_gen.provider if final_gen else "stub",
            model=final_gen.model if final_gen else "",
            prompt_tokens=final_gen.prompt_tokens if final_gen else 0,
            completion_tokens=final_gen.completion_tokens if final_gen else 0,
            stage_latency_ms=timings)
        result.latency_ms = round((time.perf_counter() - started) * 1000, 2)
        metrics.record_latency(result.latency_ms)
        yield "done", result
