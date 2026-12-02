"""Offline generative-RAG tests; no API or embedding model downloads."""

import unittest
from types import SimpleNamespace

from src.llm_answer import INSUFFICIENT_EVIDENCE, generate_grounded_answer


class FakeClient:
    def __init__(self, answer):
        self.answer = answer
        self.calls = []
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=self.create)
        )

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=self.answer))]
        )


class TestLLMAnswer(unittest.TestCase):
    @staticmethod
    def _document():
        return SimpleNamespace(
            page_content="A LEFT JOIN keeps every row from the left table.",
            metadata={"source": "joins.md", "chunk_id": 2},
        )

    def test_answer_with_valid_citation(self):
        fake = FakeClient("A LEFT JOIN preserves left rows [1].")
        result = generate_grounded_answer(
            "What does LEFT JOIN do?", [self._document()], client=fake,
            model="test-model",
        )
        self.assertIn("[1]", result)
        self.assertEqual(len(fake.calls), 1)
        self.assertIn("joins.md", fake.calls[0]["messages"][1]["content"])
        self.assertEqual(fake.calls[0]["model"], "test-model")

    def test_no_evidence_never_contacts_model(self):
        fake = FakeClient("Should never be requested [1].")
        self.assertEqual(
            generate_grounded_answer("Unknown?", [], client=fake),
            INSUFFICIENT_EVIDENCE,
        )
        self.assertEqual(fake.calls, [])

    def test_unknown_source_marker_is_rejected(self):
        fake = FakeClient("Unsupported claim [2].")
        with self.assertRaisesRegex(RuntimeError, "citations"):
            generate_grounded_answer("Question", [self._document()], client=fake)

    def test_missing_citation_is_rejected(self):
        fake = FakeClient("Uncited factual claim.")
        with self.assertRaisesRegex(RuntimeError, "citations"):
            generate_grounded_answer("Question", [self._document()], client=fake)

    def test_invalid_first_citation_is_retried_and_validated(self):
        fake = FakeClient("Incorrectly formatted answer")
        responses = iter([
            "An answer with no citation.",
            "A LEFT JOIN preserves left rows [1].",
        ])

        def scripted_create(**kwargs):
            fake.calls.append(kwargs)
            return SimpleNamespace(choices=[SimpleNamespace(
                message=SimpleNamespace(content=next(responses))
            )])

        fake.chat.completions.create = scripted_create
        result = generate_grounded_answer(
            "What does LEFT JOIN do?", [self._document()], client=fake,
        )
        self.assertIn("[1]", result)
        self.assertEqual(len(fake.calls), 2)
        self.assertIn("CITATION FORMAT REQUIREMENT", fake.calls[1]["messages"][0]["content"])

    def test_two_invalid_citation_attempts_still_fail(self):
        fake = FakeClient("Unsupported answer without a marker")
        with self.assertRaisesRegex(RuntimeError, "citations"):
            generate_grounded_answer("Question", [self._document()], client=fake)
        self.assertEqual(len(fake.calls), 2)

    def test_model_explicit_abstention(self):
        fake = FakeClient(INSUFFICIENT_EVIDENCE)
        self.assertEqual(
            generate_grounded_answer("Question", [self._document()], client=fake),
            INSUFFICIENT_EVIDENCE,
        )


if __name__ == "__main__":
    unittest.main()
