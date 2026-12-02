"""Exercise the *real* LangGraph graph, with deterministic local fakes.

Unlike test_doc_agent.py (which replaces LangGraph itself), these checks
compile and invoke the installed StateGraph implementation. Only the LLM
and retriever are faked; no Ollama, API credentials, Chroma, or downloads.
"""

import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from langgraph.graph import StateGraph  # noqa: F401; must be installed in CI

from src.doc_agent import run_document_agent
from src.llm_answer import INSUFFICIENT_EVIDENCE, generate_grounded_answer


DOCUMENT_ID = "a" * 32


def tool_message(query="LEFT JOIN rows", *, name="search_current_document", extra=None):
    arguments = {"query": query}
    if extra:
        arguments.update(extra)
    function = SimpleNamespace(name=name, arguments=json.dumps(arguments))
    return SimpleNamespace(tool_calls=[SimpleNamespace(function=function)])


def completion(message):
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


class PlannerClient:
    def __init__(self, message):
        self.message = message
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return completion(self.message)


class AnswerClient:
    def __init__(self, *answers):
        self.answers = iter(answers)
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return completion(SimpleNamespace(content=next(self.answers)))


def sample_chunk():
    return SimpleNamespace(
        page_content="A LEFT JOIN keeps every row from the left table.",
        metadata={"source": "joins.md", "chunk_id": 1, "relevance_score": 0.91},
    )


class TestInstalledLangGraphIntegration(unittest.TestCase):
    def test_graph_searches_active_document_and_checks_citations(self):
        planner = PlannerClient(tool_message())
        answer_client = AnswerClient("A LEFT JOIN preserves left rows [1].")
        queries = []
        document = sample_chunk()

        def retrieve(query, *, document_id):
            queries.append((query, document_id))
            return [document]

        result = run_document_agent(
            "Explain LEFT JOIN", document_id=DOCUMENT_ID,
            client=planner, retriever=retrieve,
            generator=lambda question, chunks: generate_grounded_answer(
                question, chunks, client=answer_client, model="fake-model"
            ),
        )
        self.assertEqual(queries, [("LEFT JOIN rows", DOCUMENT_ID)])
        self.assertEqual(result["answer"], "A LEFT JOIN preserves left rows [1].")
        self.assertEqual(result["documents"], [document])
        self.assertEqual(result["search_query"], "LEFT JOIN rows")
        self.assertTrue(result["tool_called"])
        self.assertEqual(len(planner.calls), 1)
        self.assertEqual(len(answer_client.calls), 1)
        self.assertEqual(planner.calls[0]["tool_choice"], "required")

    def test_graph_abstains_without_evidence_and_skips_generation(self):
        planner = PlannerClient(tool_message("moon landing year"))
        queries = []

        def retrieve(query, *, document_id):
            queries.append((query, document_id))
            return []

        def do_not_generate(*args):
            raise AssertionError("Generation must not happen without evidence")

        result = run_document_agent(
            "What year did humans land on the moon?", document_id=DOCUMENT_ID,
            client=planner, retriever=retrieve, generator=do_not_generate,
        )
        self.assertEqual(queries, [("moon landing year", DOCUMENT_ID)])
        self.assertEqual(result["answer"], INSUFFICIENT_EVIDENCE)
        self.assertEqual(result["documents"], [])
        self.assertTrue(result["tool_called"])

    def test_graph_rejects_unapproved_tool_without_retrieval(self):
        planner = PlannerClient(tool_message(name="read_local_file"))

        def do_not_retrieve(*args, **kwargs):
            raise AssertionError("Invalid tool must never run")

        result = run_document_agent(
            "Read a private file", document_id=DOCUMENT_ID,
            client=planner, retriever=do_not_retrieve,
        )
        self.assertFalse(result["tool_called"])
        self.assertEqual(result["answer"], INSUFFICIENT_EVIDENCE)

    def test_graph_rejects_model_attempt_to_select_document(self):
        planner = PlannerClient(tool_message(extra={"document_id": "b" * 32}))

        def do_not_retrieve(*args, **kwargs):
            raise AssertionError("Model-supplied document ID must be rejected")

        result = run_document_agent(
            "Find other documents", document_id=DOCUMENT_ID,
            client=planner, retriever=do_not_retrieve,
        )
        self.assertFalse(result["tool_called"])
        self.assertEqual(result["documents"], [])
        self.assertEqual(result["answer"], INSUFFICIENT_EVIDENCE)

    def test_graph_retries_missing_citation_but_keeps_validation(self):
        answer_client = AnswerClient(
            "A LEFT JOIN preserves left rows.",
            "A LEFT JOIN preserves left rows [1].",
        )
        result = run_document_agent(
            "Explain LEFT JOIN", document_id=DOCUMENT_ID,
            client=PlannerClient(tool_message()),
            retriever=lambda query, *, document_id: [sample_chunk()],
            generator=lambda question, chunks: generate_grounded_answer(
                question, chunks, client=answer_client, model="fake-model"
            ),
        )
        self.assertEqual(result["answer"], "A LEFT JOIN preserves left rows [1].")
        self.assertEqual(len(answer_client.calls), 2)

    def test_rag_chain_dispatch_exposes_tool_metadata_and_sources(self):
        # Exercise the actual application entry point and the actual graph.
        from src.rag_chain import answer_question
        real_agent = run_document_agent
        planner = PlannerClient(tool_message())

        def injected_agent(question, *, document_id):
            return real_agent(
                question, document_id=document_id, client=planner,
                retriever=lambda query, *, document_id: [sample_chunk()],
                generator=lambda question, chunks: "LEFT JOIN keeps left rows [1].",
            )

        with patch("src.doc_agent.run_document_agent", side_effect=injected_agent):
            result = answer_question(
                "Explain LEFT JOIN", document_id=DOCUMENT_ID, mode="agent"
            )
        self.assertEqual(result["mode"], "agent")
        self.assertEqual(result["answer"], "LEFT JOIN keeps left rows [1].")
        self.assertEqual(result["agent_search_query"], "LEFT JOIN rows")
        self.assertTrue(result["agent_tool_called"])
        self.assertEqual(len(result["sources"]), 1)
        self.assertEqual(result["sources"][0]["source"], "joins.md")
        self.assertEqual(result["sources"][0]["chunk_id"], 1)


if __name__ == "__main__":
    unittest.main()
