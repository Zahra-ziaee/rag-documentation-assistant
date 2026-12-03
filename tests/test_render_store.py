"""Deterministic tests: no FastEmbed model downloads or external API calls."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np

from src.render_store import (
    EMBEDDING_DIM, MAX_RENDER_CHUNKS, MAX_RENDER_UPLOAD_BYTES,
    RenderIndex, read_render_text,
)
from src.rag_chain import answer_question

ID = "a" * 32
OTHER_ID = "b" * 32


def chunk(text, chunk_id=1):
    return SimpleNamespace(page_content=text, metadata={"source": "demo.txt", "chunk_id": chunk_id})


def fake_encode(texts):
    vectors = []
    for text in texts:
        vector = np.zeros(EMBEDDING_DIM, dtype=np.float32)
        vector[0 if "sql" in text.lower() else 1] = 2.0
        vectors.append(vector)
    return vectors


class TestRenderStore(unittest.TestCase):
    def test_relevant_and_irrelevant(self):
        index = RenderIndex([chunk("SQL GROUP BY")], document_id=ID, embedder=fake_encode)
        self.assertEqual(index.retrieve("SQL", document_id=ID)[0].metadata["relevance_score"], 1.0)
        self.assertEqual(index.retrieve("earthquakes", document_id=ID), [])

    def test_document_scope(self):
        index = RenderIndex([chunk("SQL")], document_id=ID, embedder=fake_encode)
        for doc_id in (OTHER_ID, "invalid"):
            with self.assertRaises(ValueError):
                index.retrieve("SQL", document_id=doc_id)

    def test_separate_index_objects_and_defensive_copy(self):
        original = chunk("SQL original")
        first = RenderIndex([original], document_id=ID, embedder=fake_encode)
        second = RenderIndex([chunk("SQL second")], document_id=OTHER_ID, embedder=fake_encode)
        original.page_content = "mutated"
        returned = first.retrieve("SQL", document_id=ID)[0]
        returned.page_content = "modified"
        returned.metadata["source"] = "wrong"
        self.assertEqual(first.retrieve("SQL", document_id=ID)[0].page_content, "SQL original")
        self.assertEqual(first.retrieve("SQL", document_id=ID)[0].metadata["source"], "demo.txt")
        self.assertEqual(second.retrieve("SQL", document_id=OTHER_ID)[0].page_content, "SQL second")

    def test_bound_and_tie_break(self):
        index = RenderIndex([chunk("SQL", i) for i in range(6)], document_id=ID, embedder=fake_encode)
        self.assertEqual([c.metadata["chunk_id"] for c in index.retrieve("SQL", document_id=ID)], [0, 1, 2, 3])
        with self.assertRaises(ValueError):
            RenderIndex([chunk("SQL")] * (MAX_RENDER_CHUNKS + 1), document_id=ID, embedder=fake_encode)
        with self.assertRaises(ValueError):
            RenderIndex([], document_id=ID, embedder=fake_encode)

    def test_invalid_vectors(self):
        for vector in ([0] * EMBEDDING_DIM, [1], [float("nan")] * EMBEDDING_DIM):
            with self.subTest(vector_length=len(vector)):
                with self.assertRaises(RuntimeError):
                    RenderIndex([chunk("SQL")], document_id=ID, embedder=lambda _: [vector])

    def test_upload_validation(self):
        self.assertEqual(read_render_text("../demo.md", b"SQL"), ("demo.md", "SQL"))
        for name, data in [
            ("demo.pdf", b"fake"), ("demo.txt", b""), ("demo.txt", b" "), ("demo.txt", b"\xff"),
            ("demo.txt", b"x" * (MAX_RENDER_UPLOAD_BYTES + 1)),
        ]:
            with self.subTest(name=name, size=len(data)):
                with self.assertRaises(ValueError):
                    read_render_text(name, data)

    def test_extract_and_generative_dispatch(self):
        index = RenderIndex([chunk("SQL GROUP BY")], document_id=ID, embedder=fake_encode)
        result = answer_question("SQL", document_id=ID, mode="extractive", retriever=index.retrieve)
        self.assertEqual(result["sources"][0]["source"], "demo.txt")
        with patch("src.rag_chain.generate_grounded_answer", return_value="SQL [1]") as fake:
            result = answer_question("SQL", document_id=ID, mode="generative", retriever=index.retrieve)
            self.assertEqual(result["answer"], "SQL [1]")
            self.assertEqual(fake.call_count, 1)

    def test_agent_dispatch_uses_only_injected_index(self):
        index = RenderIndex([chunk("SQL GROUP BY")], document_id=ID, embedder=fake_encode)

        def agent(question, *, document_id, retriever):
            return {"documents": retriever("SQL", document_id=document_id),
                    "answer": "SQL [1]", "search_query": "SQL", "tool_called": True}

        with patch("src.doc_agent.run_document_agent", side_effect=agent):
            result = answer_question("SQL", document_id=ID, mode="agent", retriever=index.retrieve)
        self.assertTrue(result["agent_tool_called"])
        self.assertEqual(result["sources"][0]["source"], "demo.txt")

    def test_empty_question(self):
        index = RenderIndex([chunk("SQL")], document_id=ID, embedder=fake_encode)
        with self.assertRaises(ValueError):
            index.retrieve(" ", document_id=ID)


if __name__ == "__main__":
    unittest.main()
