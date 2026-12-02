"""Offline tests of the limits and correctness of answer-quality checks."""

import unittest
from src.answer_metrics import (
    assess_answer, summarize_automatic, make_review_template, summarize_manual_reviews,
)
from src.llm_answer import INSUFFICIENT_EVIDENCE
from scripts.evaluate_answers import pick_cases


def row(case_id, answerable, answer, chunks, gold=None, *, failed=False):
    return {
        "id": case_id,
        "answerable": answerable,
        "model_called": bool(chunks),
        "checks": assess_answer(
            answerable=answerable, answer=answer,
            retrieved_chunk_ids=chunks, gold_chunk_ids=gold,
            generation_error=failed,
        ),
    }


class AnswerQualityMetricsTest(unittest.TestCase):
    def test_marker_refers_to_rank_not_chunk_number(self):
        result = assess_answer(answerable=True, answer="LEFT JOIN includes all left rows [1].",
                               retrieved_chunk_ids=[7, 4], gold_chunk_ids={7})
        self.assertTrue(result["valid_citation_markers"])
        self.assertTrue(result["cites_gold_chunk"])

    def test_citation_to_non_gold_is_not_gold_alignment(self):
        result = assess_answer(answerable=True, answer="Statement [1].",
                               retrieved_chunk_ids=[8, 2], gold_chunk_ids={2})
        self.assertTrue(result["valid_citation_markers"])
        self.assertFalse(result["cites_gold_chunk"])

    def test_invalid_source_marker_is_detected(self):
        result = assess_answer(answerable=True, answer="Statement [3].",
                               retrieved_chunk_ids=[2], gold_chunk_ids={2})
        self.assertFalse(result["valid_citation_markers"])
        self.assertFalse(result["cites_gold_chunk"])

    def test_missing_citation_is_invalid_for_answer(self):
        result = assess_answer(answerable=True, answer="Uncited statement.",
                               retrieved_chunk_ids=[2], gold_chunk_ids={2})
        self.assertFalse(result["valid_citation_markers"])

    def test_exact_abstention_is_not_citation_failure(self):
        result = assess_answer(answerable=False, answer=INSUFFICIENT_EVIDENCE,
                               retrieved_chunk_ids=[])
        self.assertTrue(result["abstained"])
        self.assertIsNone(result["valid_citation_markers"])

    def test_generation_error_excluded_from_abstention_rate(self):
        result = row("negative", False, None, [3], failed=True)
        summary = summarize_automatic([result])
        self.assertEqual(summary["negative_abstention_rate"], 0.0)
        self.assertEqual(summary["generation_error_count"], 1)

    def test_summary_separates_missing_gold_and_success(self):
        rows = [
            row("positive1", True, "Correct [1].", [9], {9}),
            row("positive2", True, INSUFFICIENT_EVIDENCE, [], {5}),
            row("negative", False, INSUFFICIENT_EVIDENCE, []),
        ]
        summary = summarize_automatic(rows)
        self.assertEqual(summary["answerable_answer_rate"], 0.5)
        self.assertEqual(summary["negative_abstention_rate"], 1.0)
        self.assertEqual(summary["gold_chunk_citation_rate_on_answered_positives"], 1.0)
        self.assertIsNone(summary["semantic_faithfulness"])

    def test_template_includes_only_eligible_answers(self):
        rows = [
            row("positive", True, "Answer [1].", [9], {9}),
            row("negative", False, INSUFFICIENT_EVIDENCE, []),
            row("failed", True, None, [4], {4}, failed=True),
        ]
        self.assertEqual([x["id"] for x in make_review_template(rows)], ["positive"])

    def test_manual_summary_null_scores_are_not_invented(self):
        summary = summarize_manual_reviews([
            {"id": "a", "faithful_to_retrieved_context": True,
             "answers_question_correctly": None, "citations_support_claims": False},
        ], {"a", "b"})
        self.assertEqual(summary["faithful_to_retrieved_context"]["pass_rate_among_reviewed"], 1.0)
        self.assertIsNone(summary["answers_question_correctly"]["pass_rate_among_reviewed"])
        self.assertEqual(summary["answers_with_review_rows"], 1)

    def test_manual_unknown_and_duplicate_rejected(self):
        with self.assertRaises(ValueError):
            summarize_manual_reviews([{"id": "not-in-report"}], {"a"})
        with self.assertRaises(ValueError):
            summarize_manual_reviews([{"id": "a"}, {"id": "a"}], {"a"})

    def test_invalid_gold_rejected(self):
        with self.assertRaises(ValueError):
            assess_answer(answerable=True, answer="Ok [1].", retrieved_chunk_ids=[1], gold_chunk_ids=set())

    def test_pick_cases_filters_in_requested_order(self):
        examples = [{"id": "sql01"}, {"id": "ml01"}]
        self.assertEqual([r["id"] for r in pick_cases(examples, ["ml01", "sql01"])], ["ml01", "sql01"])
        with self.assertRaises(ValueError):
            pick_cases(examples, ["unknown"])


if __name__ == "__main__":
    unittest.main()
