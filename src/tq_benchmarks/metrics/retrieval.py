"""Retrieval quality metrics.

Standard IR metrics plus multi-needle extensions.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class RetrievalMetrics:
    """Retrieval metrics for a single query or aggregated."""
    recall_at_k: float = 0.0
    mrr: float = 0.0
    hit_rate: float = 0.0
    precision_at_k: float = 0.0
    num_gold: int = 0
    top_k: int = 0

    def to_dict(self) -> dict:
        return {
            "recall_at_k": self.recall_at_k,
            "mrr": self.mrr,
            "hit_rate": self.hit_rate,
            "precision_at_k": self.precision_at_k,
            "num_gold": self.num_gold,
            "top_k": self.top_k,
        }


def compute_retrieval_metrics(
    retrieved_indices: list[int],
    gold_indices: list[int],
) -> RetrievalMetrics:
    """Compute retrieval metrics for a single query."""
    if not gold_indices:
        return RetrievalMetrics(recall_at_k=1.0, hit_rate=1.0, top_k=len(retrieved_indices))

    gold_set = set(gold_indices)
    k = len(retrieved_indices)
    retrieved_gold = sum(1 for idx in retrieved_indices if idx in gold_set)
    recall = retrieved_gold / len(gold_indices)
    precision = retrieved_gold / k if k > 0 else 0.0
    hit = 1.0 if retrieved_gold > 0 else 0.0

    mrr = 0.0
    for rank, idx in enumerate(retrieved_indices, start=1):
        if idx in gold_set:
            mrr = 1.0 / rank
            break

    return RetrievalMetrics(
        recall_at_k=recall, mrr=mrr, hit_rate=hit, precision_at_k=precision,
        num_gold=len(gold_indices), top_k=k,
    )


def aggregate_metrics(metrics_list: list[RetrievalMetrics]) -> RetrievalMetrics:
    """Average metrics over a list."""
    if not metrics_list:
        return RetrievalMetrics()
    n = len(metrics_list)
    return RetrievalMetrics(
        recall_at_k=sum(m.recall_at_k for m in metrics_list) / n,
        mrr=sum(m.mrr for m in metrics_list) / n,
        hit_rate=sum(m.hit_rate for m in metrics_list) / n,
        precision_at_k=sum(m.precision_at_k for m in metrics_list) / n,
        num_gold=round(sum(m.num_gold for m in metrics_list) / n),
        top_k=metrics_list[0].top_k if metrics_list else 0,
    )
