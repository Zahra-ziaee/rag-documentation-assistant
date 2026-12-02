"""Pure, deterministic offline checks for the labelled retrieval benchmark."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.evaluate_retrieval import load_examples, relevant_chunk_ids
from src.retrieval_metrics import aggregate_results, evaluate_ranking

ROOT = Path(__file__).resolve().parents[1]


class FakeChunk:
    def __init__(self, number, content):
        self.metadata = {"chunk_id": number}
        self.page_content = content


class TestRetrievalMetrics(unittest.TestCase):
    def test_perfect_first_rank(self):
        row = evaluate_ranking([7, 3, 5], {7})
        self.assertEqual(row["hit@1"], 1.0)
        self.assertEqual(row["recall@1"], 1.0)
        self.assertEqual(row["reciprocal_rank"], 1.0)

    def test_second_rank(self):
        row = evaluate_ranking([2, 5, 6], {5})
        self.assertEqual(row["hit@1"], 0.0)
        self.assertEqual(row["recall@3"], 1.0)
        self.assertEqual(row["reciprocal_rank"], 0.5)

    def test_missing_relevant_chunk(self):
        row = evaluate_ranking([1, 2], {9})
        self.assertEqual(row["reciprocal_rank"], 0.0)
        self.assertEqual(row["hit@4"], 0.0)
        self.assertIsNone(row["first_relevant_rank"])

    def test_recall_counts_all_gold_chunks(self):
        row = evaluate_ranking([4, 1, 7], {1, 7})
        self.assertEqual(row["recall@1"], 0.0)
        self.assertEqual(row["recall@3"], 1.0)
        self.assertEqual(row["reciprocal_rank"], 0.5)

    def test_duplicate_ranked_ids_rejected(self):
        with self.assertRaises(ValueError):
            evaluate_ranking([2, 2], {2})

    def test_empty_gold_rejected(self):
        with self.assertRaises(ValueError):
            evaluate_ranking([1], set())

    def test_aggregate_separates_negative_cases(self):
        first = {"answerable": True, "retrieved_ids": [1], **evaluate_ranking([1], {1})}
        second = {"answerable": True, "retrieved_ids": [], **evaluate_ranking([], {2})}
        negative = {"answerable": False, "retrieved_ids": []}
        summary = aggregate_results([first, second, negative])
        self.assertEqual(summary["positive_queries"], 2)
        self.assertEqual(summary["negative_queries"], 1)
        self.assertEqual(summary["hit@1"], 0.5)
        self.assertEqual(summary["mrr"], 0.5)
        self.assertEqual(summary["negative_abstention_rate"], 1.0)

    def test_evidence_mapping_finds_one_or_more_chunks(self):
        chunks = [FakeChunk(1, "A proof says the model is local."),
                  FakeChunk(2, "Only a prediction is returned.")]
        self.assertEqual(relevant_chunk_ids(chunks, "the model is local"), {1})
        with self.assertRaises(ValueError):
            relevant_chunk_ids(chunks, "no evidence in these chunks")

    def test_benchmark_labels_exist_in_committed_corpus(self):
        examples = load_examples(ROOT / "evaluation" / "questions.jsonl")
        self.assertGreaterEqual(sum(case["answerable"] for case in examples), 10)
        self.assertGreaterEqual(sum(not case["answerable"] for case in examples), 2)
        for case in examples:
            text = (ROOT / "evaluation" / "corpus" / case["document"]).read_text(encoding="utf-8")
            if case["answerable"]:
                self.assertIn(case["evidence"], text)
            else:
                self.assertIsNone(case["evidence"])

    def test_invalid_gold_label_is_rejected(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "bad.jsonl"
            path.write_text(json.dumps({
                "id": "bad1", "document": "a.md", "question": "Question?",
                "answerable": False, "evidence": "should be null",
            }) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "null evidence"):
                load_examples(path)


if __name__ == "__main__":
    unittest.main()
