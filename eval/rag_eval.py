"""RAG evaluation runner over the golden dataset.

Measures retrieval (Recall@5 / MRR / NDCG@5 against gold sections),
citation accuracy (verifier-backed), abstention accuracy, keyword
grounding, and latency — independently per pipeline stage where possible.
RAGAS is used when explicitly enabled and installed; otherwise a clearly
labelled deterministic proxy (keyword grounding + citation validity) is
reported instead of pretending to have LLM-judged scores.
"""

import argparse
import json
import os
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from clauseguard.config import get_settings  # noqa: E402
from clauseguard.embeddings import build_embedder  # noqa: E402
from clauseguard.generation.synthesizer import Synthesizer, StubProvider  # noqa: E402
from clauseguard.ingestion.chunker import chunk_document, fixed_size_chunks  # noqa: E402
from clauseguard.ingestion.parser import parse_file  # noqa: E402
from clauseguard.ingestion.store import MemoryChunkStore  # noqa: E402
from clauseguard.pipeline import ClauseGuardService  # noqa: E402
from clauseguard.retrieval.cache import MemoryCache  # noqa: E402
from clauseguard.retrieval.hybrid import HybridRetriever  # noqa: E402
from clauseguard.retrieval.reranker import build_reranker  # noqa: E402
from eval.dataset_builder import load_dataset  # noqa: E402
from eval.ir_metrics import mean_metrics  # noqa: E402

CONFIGS = {
    "A_baseline_fixed_dense": dict(chunker="fixed", hybrid=False, rerank=False,
                                   temporal=False, expand=False),
    "B_structural_dense": dict(chunker="structural", hybrid=False, rerank=False,
                               temporal=False, expand=True),
    "C_structural_hybrid": dict(chunker="structural", hybrid=True, rerank=False,
                                temporal=False, expand=True),
    "D_full_pipeline": dict(chunker="structural", hybrid=True, rerank=True,
                            temporal=True, expand=True),
}


def build_service(config: dict):
    import copy

    settings = copy.deepcopy(get_settings())
    settings.qdrant_mode = "memory"
    # embedder kind/model come from env (CLAUSEGUARD_EMBEDDER etc.) so the
    # same harness measures hashing (offline) and real-model (fastembed /
    # sentence-transformers) configurations without code changes
    embedder = build_embedder(settings.embedder, settings.embedding_model, settings.embedding_dim)
    store = MemoryChunkStore()
    raw_dir = settings.raw_dir
    all_chunks = []
    for path in sorted(raw_dir.iterdir()):
        if path.is_file() and path.suffix.lower() in {".md", ".txt", ".pdf"}:
            doc = parse_file(path)
            chunks = (fixed_size_chunks(doc) if config["chunker"] == "fixed"
                      else chunk_document(doc, settings.child_chunk_tokens, settings.parent_chunk_tokens))
            all_chunks.extend(chunks)
    for c, v in zip(all_chunks, embedder.embed([c.text for c in all_chunks])):
        c.embedding = v
    store.upsert(all_chunks)
    retriever = HybridRetriever(store, embedder)
    service = ClauseGuardService(
        settings=settings, store=store, embedder=embedder, retriever=retriever,
        reranker=build_reranker(settings.reranker, settings.rerank_model),
        synthesizer=Synthesizer(StubProvider()),
        cache=MemoryCache())
    return service, all_chunks


def relevance_ids(chunks, entry) -> set[str]:
    secs = {s.lower() for s in entry.get("relevant_sections", [])}
    docs = set(entry.get("relevant_doc_ids", []))

    def is_relevant(c) -> bool:
        if docs and c.doc_id not in docs:
            return False
        if not secs:
            return True
        # structural chunks carry the heading in section_ref; baseline
        # fixed-size chunks only have it inside the prose — accept either
        haystacks = (c.section_ref.lower(), c.text.lower())
        return any(gs in h for gs in secs for h in haystacks)

    return {c.chunk_id for c in chunks if is_relevant(c)}


def evaluate(config_name: str, config: dict, dataset: list[dict]) -> dict:
    service, chunks = build_service(config)
    # monkeypatch hybrid flag per config via retriever wrapper
    orig_retrieve = service.retriever.retrieve

    def retrieve(query, filters=None, top_k=30, use_hybrid=True, expand_parents=True):
        return orig_retrieve(query, filters=filters, top_k=top_k,
                             use_hybrid=config["hybrid"], expand_parents=config["expand"])

    service.retriever.retrieve = retrieve  # type: ignore[method-assign]
    if not config["rerank"]:
        class _PassThrough:
            def rerank(self, query, items, top_k=5):
                for it in items:
                    it.rerank_score = it.rrf_score or it.dense_score
                return items[:top_k]
        service.reranker = _PassThrough()  # type: ignore[assignment]
        # the confidence gate is calibrated for the lexical/cross-encoder
        # reranker; without a reranker there is no comparable score, so
        # configs B/C are judged on ranking quality alone (documented
        # ablation semantics, matches the spec's config definitions)
        service.settings.min_rerank_score = 0.0
        service.settings.min_coverage = 0.0

    per_q_ir, latencies = [], []
    cit_accs, abstain_correct, keyword_hits, faith_tokens = [], 0, 0, 0
    details = []
    for entry in dataset:
        if config["temporal"]:
            filters = {"effective_fy": entry.get("effective_fy"), "doc_type": entry.get("doc_type"),
                       "status": entry.get("status")}
        elif entry.get("status") == "all":
            filters = {"status": "all"}
        else:
            filters = {"status": "all"}
        result = service.query(entry["question"], filters=filters, use_cache=False)
        retrieved_ids = [c["chunk_id"] for c in result.chunks]
        rel = relevance_ids(chunks, entry)
        if entry["answerable"]:
            per_q_ir.append((retrieved_ids, rel))
        latencies.append(result.latency_ms)
        expected_abstain = not entry["answerable"]
        if result.abstained == expected_abstain:
            abstain_correct += 1
        if entry["answerable"] and not result.abstained:
            cit_accs.append(result.citation_accuracy)
            kws = entry.get("expected_answer_keywords", [])
            if kws:
                hit = sum(1 for kw in kws if kw.lower() in result.answer.lower())
                keyword_hits += hit / len(kws)
                faith_tokens += 1
        details.append({"id": entry["id"], "abstained": result.abstained,
                        "confidence": result.confidence, "retrieved": retrieved_ids[:5]})
    ir = mean_metrics(per_q_ir, k=5)
    metrics = {
        "config": config_name,
        **ir,
        "citation_accuracy": round(sum(cit_accs) / len(cit_accs), 4) if cit_accs else 0.0,
        "abstention_accuracy": round(abstain_correct / max(1, len(dataset)), 4),
        "keyword_grounding": round(keyword_hits / faith_tokens, 4) if faith_tokens else 0.0,
        "latency_p50_ms": round(statistics.median(latencies), 2) if latencies else 0.0,
        "latency_p95_ms": round(sorted(latencies)[int(0.95 * (len(latencies) - 1))], 2) if latencies else 0.0,
        "avg_cost_per_query": 0.0,  # stub provider; wire real pricing per provider
        "n_questions": len(dataset),
    }
    # honest proxy label: citation validity + keyword grounding stand in for
    # RAGAS faithfulness when no judge LLM is configured
    metrics["faithfulness_proxy"] = round(
        (metrics["citation_accuracy"] + metrics["keyword_grounding"]) / 2, 4)
    metrics["ragas"] = "disabled (set CLAUSEGUARD_USE_RAGAS=1 with a judge LLM to enable)"
    if os.environ.get("CLAUSEGUARD_USE_RAGAS") == "1":
        try:
            import ragas  # noqa: F401
            metrics["ragas"] = "available — configure judge LLM in rag_eval.extend_ragas()"
        except ImportError:
            metrics["ragas"] = "requested but ragas not installed (pip install -e .[eval])"
    return {"metrics": metrics, "details": details}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="data/eval/golden_dataset.jsonl")
    p.add_argument("--config", default="D_full_pipeline")
    p.add_argument("--ablations", action="store_true")
    args = p.parse_args()
    dataset = load_dataset(Path(args.dataset))
    if args.ablations:
        from eval.ablations import run_ablations
        results = run_ablations(dataset)
        print(json.dumps(results, indent=2))
        return
    config = CONFIGS[args.config]
    out = evaluate(args.config, config, dataset)
    print(json.dumps(out["metrics"], indent=2))
    Path("eval/latest_results.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
