"""Deterministic information-retrieval metrics: Recall@K, MRR, NDCG@K."""

import math


def recall_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    hits = len(set(retrieved[:k]) & relevant)
    return hits / len(relevant)


def reciprocal_rank(retrieved: list[str], relevant: set[str]) -> float:
    for i, doc in enumerate(retrieved):
        if doc in relevant:
            return 1.0 / (i + 1)
    return 0.0


def ndcg_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    dcg = 0.0
    for i, doc in enumerate(retrieved[:k]):
        if doc in relevant:
            dcg += 1.0 / math.log2(i + 2)
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(k, len(relevant))))
    return dcg / ideal if ideal else 0.0


def mean_metrics(per_question: list[tuple[list[str], set[str]]], k: int = 5) -> dict:
    if not per_question:
        return {"recall_at_k": 0.0, "mrr": 0.0, f"ndcg_at_{k}": 0.0}
    recalls = [recall_at_k(r, rel, k) for r, rel in per_question]
    rrs = [reciprocal_rank(r, rel) for r, rel in per_question]
    ndcgs = [ndcg_at_k(r, rel, k) for r, rel in per_question]
    return {
        "recall_at_k": round(sum(recalls) / len(recalls), 4),
        "mrr": round(sum(rrs) / len(rrs), 4),
        f"ndcg_at_{k}": round(sum(ndcgs) / len(ndcgs), 4),
    }
