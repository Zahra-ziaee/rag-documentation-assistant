"""Pure retrieval metrics used by the local, labelled RAG benchmark.

These functions intentionally make no model, Chroma, or network calls.
Positive-case Recall@K counts all ground-truth relevant chunk IDs, while
Hit@K asks whether at least one such chunk was retrieved. MRR uses the
rank of the first matching chunk in the returned (thresholded) list.
"""

from __future__ import annotations


def evaluate_ranking(ranked_ids: list[int], relevant_ids: set[int], ks=(1, 3, 4)) -> dict:
    """Score ordered and relevance-filtered chunk IDs for one positive query."""
    if not relevant_ids:
        raise ValueError("Positive queries need at least one gold chunk ID.")
    if len(ranked_ids) != len(set(ranked_ids)):
        raise ValueError("Ranked chunk IDs cannot contain duplicates.")
    if not ks or any(not isinstance(k, int) or isinstance(k, bool) or k < 1 for k in ks):
        raise ValueError("ks must be a non-empty sequence of positive integers.")

    output = {}
    for k in ks:
        retrieved = set(ranked_ids[:k])
        matches = len(retrieved.intersection(relevant_ids))
        output[f"recall@{k}"] = matches / len(relevant_ids)
        output[f"hit@{k}"] = float(matches > 0)

    first_rank = next(
        (rank for rank, chunk_id in enumerate(ranked_ids, start=1) if chunk_id in relevant_ids),
        None,
    )
    output["reciprocal_rank"] = 1.0 / first_rank if first_rank else 0.0
    output["first_relevant_rank"] = first_rank
    return output


def aggregate_results(rows: list[dict], ks=(1, 3, 4)) -> dict:
    """Summarize positive retrieval and negative (abstention) cases separately."""
    positives = [row for row in rows if row["answerable"]]
    negatives = [row for row in rows if not row["answerable"]]
    if not positives:
        raise ValueError("At least one positive question is required.")

    metrics = {"positive_queries": len(positives), "negative_queries": len(negatives)}
    for k in ks:
        for name in (f"recall@{k}", f"hit@{k}"):
            metrics[name] = sum(row[name] for row in positives) / len(positives)
    metrics["mrr"] = sum(row["reciprocal_rank"] for row in positives) / len(positives)
    metrics["negative_abstention_rate"] = (
        sum(not row["retrieved_ids"] for row in negatives) / len(negatives)
        if negatives else None
    )
    return metrics
