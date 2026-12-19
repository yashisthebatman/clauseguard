"""End-to-end query pipeline: cache -> hybrid retrieve -> rerank ->
confidence gate (forced abstention) -> parent expansion -> generate ->
citation verification. Every stage is timed and traced.
"""

import json
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import UTC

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

    # -- user uploads ---------------------------------------------------------
    ALLOWED_UPLOAD_EXTENSIONS = frozenset({".pdf", ".md", ".markdown", ".txt"})

    def upload_document(self, data: bytes, filename: str, *, effective_fy: str = "2025-26",
                        doc_type: str = "manual", status: str = "active",
                        title: str = "") -> dict:
        """Validate, persist, parse and index a user-uploaded document.

        Files are stored under data/uploads/ with a .meta.json sidecar, so
        they survive restarts (re-indexed by ingest_dir) and can be deleted
        cleanly. Raises ValueError with a user-facing reason on any problem.
        """
        import hashlib
        import json as _json
        import re
        from datetime import datetime
        from pathlib import Path

        from clauseguard.ingestion.indexer import Indexer

        safe_name = Path(filename).name.strip()
        ext = Path(safe_name).suffix.lower()
        if not safe_name or ext not in self.ALLOWED_UPLOAD_EXTENSIONS:
            raise ValueError(f"Unsupported file type '{ext or filename}'. "
                             "Upload a PDF, Markdown or text file.")
        rename = re.sub(r"[^A-Za-z0-9._-]+", "-", safe_name).strip("-") or "document"
        if len(data) == 0:
            raise ValueError("File is empty.")
        if ext == ".pdf" and not data.startswith(b"%PDF"):
            raise ValueError("This file does not look like a valid PDF (missing %PDF header).")
        if len(data) > self.settings.max_upload_mb * 1024 * 1024:
            raise ValueError(f"File exceeds the {self.settings.max_upload_mb} MB upload limit.")
        digest = hashlib.sha256(data).hexdigest()[:12]
        doc_id = f"upload-{digest}"
        stored_name = f"{digest}-{rename}"
        upload_dir = self.settings.upload_dir
        upload_dir.mkdir(parents=True, exist_ok=True)
        dest = upload_dir / stored_name
        dest.write_bytes(data)
        sidecar = {
            "doc_id": doc_id,
            "doc_title": title or Path(rename).stem,
            "publisher": "User upload",
            "source_url": "",
            "effective_fy": effective_fy or "2025-26",
            "doc_type": doc_type or "manual",
            "status": status or "active",
            "original_filename": filename,
            "uploaded_at": datetime.now(UTC).isoformat(),
        }
        (upload_dir / (stored_name + ".meta.json")).write_text(
            _json.dumps(sidecar, indent=2), encoding="utf-8")
        try:
            indexer = Indexer(self.settings, store=self.store, embedder=self.embedder)
            result = indexer.ingest_file(dest, force=True)
        except Exception as exc:
            # Windows parsers (PyMuPDF) may still hold the file handle when
            # they throw; lock-tolerant cleanup must never mask the real error
            for stale in (dest, upload_dir / (stored_name + ".meta.json")):
                try:
                    stale.unlink(missing_ok=True)
                except OSError:
                    pass
            raise ValueError(f"Could not parse this document: {exc}") from exc
        self.retriever._bm25_dirty = True
        return {"doc_id": doc_id, "filename": stored_name, "original_filename": filename,
                "chunks": result["chunks"], "effective_fy": sidecar["effective_fy"],
                "doc_type": sidecar["doc_type"], "status": sidecar["status"]}

    def delete_document(self, doc_id: str) -> dict:
        """Remove a document's vectors and files. Works for uploads and
        indexed corpus docs alike (vectors only)."""
        import json as _json

        removed_files = 0
        upload_dir = self.settings.upload_dir
        if upload_dir.exists():
            for sidecar in upload_dir.glob("*.meta.json"):
                try:
                    meta = _json.loads(sidecar.read_text(encoding="utf-8"))
                except Exception:  # noqa: BLE001, S112
                    continue
                if meta.get("doc_id") == doc_id:
                    stored = upload_dir / sidecar.name[: -len(".meta.json")]
                    for f in (stored, sidecar):
                        try:
                            f.unlink(missing_ok=True)
                        except OSError:
                            pass
                    removed_files += 1
        if hasattr(self.store, "delete_by_doc"):
            self.store.delete_by_doc(doc_id)
        manifest_path = self.settings.data_dir / "index_manifest.json"
        if manifest_path.exists():
            try:
                manifest = _json.loads(manifest_path.read_text())
                prefix = doc_id.replace("upload-", "")
                changed_keys = [k for k in manifest if prefix and k.startswith(prefix)]
                for key in changed_keys:
                    del manifest[key]
                if changed_keys:
                    manifest_path.write_text(_json.dumps(manifest, indent=2))
            except Exception:  # noqa: BLE001, S110
                pass
        self.retriever._bm25_dirty = True
        return {"doc_id": doc_id, "files_removed": removed_files}

    def list_uploads(self) -> list[dict]:
        import json as _json

        out = []
        upload_dir = self.settings.upload_dir
        if upload_dir.exists():
            for sidecar in sorted(upload_dir.glob("*.meta.json")):
                try:
                    out.append(_json.loads(sidecar.read_text(encoding="utf-8")))
                except Exception:  # noqa: BLE001, S112
                    continue
        return out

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
            if self.settings.upload_dir.exists():
                dirs.append(self.settings.upload_dir)
        results = []
        for d in dirs:
            results.extend(indexer.ingest_dir(d, force=effective_force))
        self.retriever._bm25_dirty = True
        return results

    def has_documents(self) -> bool:
        try:
            return len(self.store.all_chunks()) > 0
        except Exception:  # noqa: BLE001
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
        # IDF-coverage gate applies for every reranker: it is the only
        # signal that catches topical traps whose distinctive tokens are
        # absent from the whole corpus (e.g. "petrol" in a GST-rates
        # passage), which both lexical and cross-encoder scores miss.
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
                "chunk_id": c.chunk_id, "doc_id": c.doc_id, "text": c.text[:1200],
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
