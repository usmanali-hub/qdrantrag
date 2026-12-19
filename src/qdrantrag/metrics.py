"""Retrieval metrics: recall@k and MRR over document rankings."""

from __future__ import annotations


def recall_at_k(ranking: list[str], gold: list[str], k: int) -> float:
    if not gold:
        return 0.0
    top = set(ranking[:k])
    return sum(1 for g in gold if g in top) / len(gold)


def reciprocal_rank(ranking: list[str], gold: list[str]) -> float:
    gold_set = set(gold)
    for i, doc in enumerate(ranking):
        if doc in gold_set:
            return 1.0 / (i + 1)
    return 0.0


def evaluate(rankings: list[list[str]], golds: list[list[str]]) -> dict:
    n = len(rankings)
    if n == 0:
        return {"recall@1": 0.0, "recall@3": 0.0, "recall@5": 0.0, "mrr": 0.0, "n": 0}
    return {
        "recall@1": sum(recall_at_k(r, g, 1) for r, g in zip(rankings, golds)) / n,
        "recall@3": sum(recall_at_k(r, g, 3) for r, g in zip(rankings, golds)) / n,
        "recall@5": sum(recall_at_k(r, g, 5) for r, g in zip(rankings, golds)) / n,
        "mrr": sum(reciprocal_rank(r, g) for r, g in zip(rankings, golds)) / n,
        "n": n,
    }
