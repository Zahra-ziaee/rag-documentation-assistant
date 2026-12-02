"""Deterministic, deliberately limited checks for generated RAG answers.

These checks DO NOT establish semantic faithfulness or factual correctness.
Those require reviewing the generated response against the actual evidence.
"""

from __future__ import annotations

import re

from src.llm_answer import INSUFFICIENT_EVIDENCE

CITATION_RE = re.compile(r"\[(\d+)\]")
MANUAL_FIELDS = (
    "faithful_to_retrieved_context",
    "answers_question_correctly",
    "citations_support_claims",
)


def assess_answer(
    *, answerable: bool, answer: str | None, retrieved_chunk_ids: list[int],
    gold_chunk_ids: set[int] | None = None, generation_error: bool = False,
) -> dict:
    """Check abstention and citation *markers* against retrieved source positions.

    Citation [1] points to the first returned chunk, not to chunk_id 1.
    Returning a citation to a gold chunk does not prove that the *claim* is
    supported by that chunk. Such judgments remain for human review.
    """
    if not isinstance(answerable, bool):
        raise ValueError("answerable must be boolean")
    if any(not isinstance(value, int) or isinstance(value, bool) for value in retrieved_chunk_ids):
        raise ValueError("chunk IDs must be integers")
    if len(retrieved_chunk_ids) != len(set(retrieved_chunk_ids)):
        raise ValueError("retrieved chunk IDs must not repeat")
    if answerable and not gold_chunk_ids:
        raise ValueError("answerable examples need nonempty gold chunk IDs")
    if not answerable and gold_chunk_ids:
        raise ValueError("negative examples must not have gold evidence")
    if generation_error:
        return {
            "generation_error": True,
            "abstained": None,
            "citation_markers": [],
            "valid_citation_markers": None,
            "cites_gold_chunk": None,
        }
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("Successful generation requires a nonempty answer")

    abstained = answer.strip() == INSUFFICIENT_EVIDENCE
    markers = [int(value) for value in CITATION_RE.findall(answer)] if not abstained else []
    valid = None if abstained else bool(markers) and all(
        1 <= marker <= len(retrieved_chunk_ids) for marker in markers
    )
    cites_gold = None
    if answerable and not abstained:
        cites_gold = bool(valid) and any(
            retrieved_chunk_ids[marker - 1] in gold_chunk_ids for marker in markers
        )
    return {
        "generation_error": False,
        "abstained": abstained,
        "citation_markers": markers,
        "valid_citation_markers": valid,
        "cites_gold_chunk": cites_gold,
    }


def summarize_automatic(rows: list[dict]) -> dict:
    """Separate conditional marker checks from question-level abstention rates."""
    if not rows:
        raise ValueError("No answer-quality rows")
    positives = [r for r in rows if r["answerable"]]
    negatives = [r for r in rows if not r["answerable"]]
    completed = [r for r in rows if not r["checks"]["generation_error"]]
    answered = [r for r in completed if not r["checks"]["abstained"]]
    answered_positive = [r for r in answered if r["answerable"]]

    def fraction(numerator: int, denominator: int):
        return round(numerator / denominator, 4) if denominator else None

    return {
        "total_questions": len(rows),
        "answerable_questions": len(positives),
        "negative_questions": len(negatives),
        "generation_error_count": len(rows) - len(completed),
        "model_calls_attempted": sum(bool(r["model_called"]) for r in rows),
        "non_abstained_answers": len(answered),
        "answerable_answer_rate": fraction(len(answered_positive), len(positives)),
        "negative_abstention_rate": fraction(
            sum(r["checks"]["abstained"] is True for r in negatives), len(negatives)
        ),
        "valid_citation_marker_rate_on_answers": fraction(
            sum(r["checks"]["valid_citation_markers"] is True for r in answered),
            len(answered),
        ),
        "gold_chunk_citation_rate_on_answered_positives": fraction(
            sum(r["checks"]["cites_gold_chunk"] is True for r in answered_positive),
            len(answered_positive),
        ),
        "semantic_faithfulness": None,
        "semantic_answer_correctness": None,
        "semantic_citation_support": None,
    }


def make_review_template(rows: list[dict]) -> list[dict]:
    """Review every non-abstaining model answer; do not score automatically."""
    return [
        {"id": row["id"], **{field: None for field in MANUAL_FIELDS}, "notes": ""}
        for row in rows
        if not row["checks"]["generation_error"] and not row["checks"]["abstained"]
    ]


def summarize_manual_reviews(reviews: list[dict], expected_ids: set[str]) -> dict:
    """Report review coverage and observed pass rates ONLY for scored answers."""
    seen = set()
    for row in reviews:
        if not isinstance(row, dict) or row.get("id") not in expected_ids:
            raise ValueError("Review references an unknown answer ID")
        if row["id"] in seen:
            raise ValueError("Duplicate review ID")
        seen.add(row["id"])
        if any(row.get(field) is not None and type(row.get(field)) is not bool for field in MANUAL_FIELDS):
            raise ValueError("Human review scores must be true, false, or null")

    stats = {"answers_available_for_review": len(expected_ids), "answers_with_review_rows": len(seen)}
    for field in MANUAL_FIELDS:
        labels = [r.get(field) for r in reviews if r.get(field) is not None]
        stats[field] = {
            "reviewed": len(labels),
            "pass_rate_among_reviewed": round(sum(labels) / len(labels), 4) if labels else None,
        }
    return stats
