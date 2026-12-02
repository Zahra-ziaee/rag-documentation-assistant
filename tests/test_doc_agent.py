"""Isolated tool parsing and bounded agent control-flow tests (no Ollama)."""
import json
import sys
import types
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from src.doc_agent import parse_search_tool_call, run_document_agent
from src.llm_answer import INSUFFICIENT_EVIDENCE

DOC_ID = "a" * 32


def fake_tool_message(*, name="search_current_document", args=None, n=1):
    if args is None:
        args = {"query": "What is LEFT JOIN?"}
    one = SimpleNamespace(function=SimpleNamespace(name=name, arguments=json.dumps(args)))
    return SimpleNamespace(tool_calls=[one] * n)


class FakeClient:
    def __init__(self, tool_message):
        self.calls = []
        self.tool_message = tool_message
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(message=self.tool_message)])


# A lightweight fake LangGraph runtime tests our node/edge control flow.
# Full integration with the installed langgraph package is verified by the user.
class FakeCompiled:
    def __init__(self, graph):
        self.graph = graph

    def invoke(self, state, config=None):
        state = dict(state)
        node = self.graph.edges["START"]
        for _ in range(8):
            state.update(self.graph.nodes[node](state))
            if node in self.graph.conditional:
                router, routes = self.graph.conditional[node]
                node = routes[router(state)]
            else:
                node = self.graph.edges[node]
            if node == "END":
                return state
        raise AssertionError("Agent exceeded bounded graph steps")


class FakeStateGraph:
    def __init__(self, schema):
        self.nodes = {}
        self.edges = {}
        self.conditional = {}

    def add_node(self, name, func): self.nodes[name] = func
    def add_edge(self, start, end): self.edges[start] = end
    def add_conditional_edges(self, start, router, routes):
        self.conditional[start] = (router, routes)
    def compile(self): return FakeCompiled(self)


class TestToolParser(unittest.TestCase):
    def test_valid_call(self):
        self.assertEqual(parse_search_tool_call(fake_tool_message()), "What is LEFT JOIN?")

    def test_missing_tool(self):
        self.assertIsNone(parse_search_tool_call(SimpleNamespace(tool_calls=[])))

    def test_rejects_multiple_tools(self):
        self.assertIsNone(parse_search_tool_call(fake_tool_message(n=2)))

    def test_rejects_other_tool(self):
        self.assertIsNone(parse_search_tool_call(fake_tool_message(name="delete_document")))

    def test_rejects_injected_document_id(self):
        self.assertIsNone(parse_search_tool_call(
            fake_tool_message(args={"query": "SQL", "document_id": "b"*32})))

    def test_rejects_blank_and_long_queries(self):
        self.assertIsNone(parse_search_tool_call(fake_tool_message(args={"query": " "})))
        self.assertIsNone(parse_search_tool_call(fake_tool_message(args={"query": "a"*301})))

    def test_rejects_invalid_json(self):
        self.assertIsNone(parse_search_tool_call(
            SimpleNamespace(tool_calls=[SimpleNamespace(function=SimpleNamespace(
                name="search_current_document", arguments="{"))])))


class TestBoundedAgent(unittest.TestCase):
    def setUp(self):
        graph = types.ModuleType("langgraph.graph")
        graph.StateGraph, graph.START, graph.END = FakeStateGraph, "START", "END"
        parent = types.ModuleType("langgraph")
        parent.graph = graph
        self.modules = patch.dict(sys.modules, {"langgraph": parent, "langgraph.graph": graph})
        self.modules.start()
        self.addCleanup(self.modules.stop)

    def test_tool_search_uses_only_active_document_id(self):
        called = []
        doc = SimpleNamespace(page_content="LEFT JOIN keeps rows", metadata={"chunk_id": 1})
        def retriever(query, *, document_id):
            called.append((query, document_id))
            return [doc]
        client = FakeClient(fake_tool_message(args={"query": "LEFT JOIN rows"}))
        answer = run_document_agent("Explain LEFT JOIN", document_id=DOC_ID,
            client=client, retriever=retriever,
            generator=lambda question, documents: "Keeps rows [1].")
        self.assertEqual(called, [("LEFT JOIN rows", DOC_ID)])
        self.assertEqual(answer["answer"], "Keeps rows [1].")
        self.assertTrue(answer["tool_called"])
        self.assertEqual(len(client.calls), 1)
        self.assertEqual(client.calls[0]["tool_choice"], "required")
        self.assertNotIn("document_id", str(client.calls[0]["tools"]))

    def test_no_evidence_skips_generation(self):
        def fail_generator(*args): raise AssertionError("No LLM generation on empty evidence")
        result = run_document_agent("How?", document_id=DOC_ID,
            client=FakeClient(fake_tool_message()), retriever=lambda q, *, document_id: [],
            generator=fail_generator)
        self.assertEqual(result["answer"], INSUFFICIENT_EVIDENCE)
        self.assertTrue(result["tool_called"])

    def test_invalid_tool_abstains_without_retrieval(self):
        def fail_retriever(*args, **kwargs): raise AssertionError("Unexpected retrieval")
        result = run_document_agent("Question", document_id=DOC_ID,
            client=FakeClient(fake_tool_message(args={"query": "a", "path": "secrets"})),
            retriever=fail_retriever)
        self.assertFalse(result["tool_called"])
        self.assertEqual(result["answer"], INSUFFICIENT_EVIDENCE)

    def test_invalid_doc_id_before_model(self):
        client = FakeClient(fake_tool_message())
        with self.assertRaises(ValueError):
            run_document_agent("Question", document_id="wrong", client=client)
        self.assertEqual(client.calls, [])

    def test_invalid_question_before_model(self):
        client = FakeClient(fake_tool_message())
        with self.assertRaises(ValueError):
            run_document_agent("", document_id=DOC_ID, client=client)
        self.assertEqual(client.calls, [])

    def test_endpoint_failure_sanitized(self):
        client = FakeClient(fake_tool_message())
        def failed(**kwargs): raise RuntimeError("secret raw provider error")
        client.chat.completions.create = failed
        with self.assertRaisesRegex(RuntimeError, "Agent tool planning failed") as cm:
            run_document_agent("Query", document_id=DOC_ID, client=client,
                retriever=lambda q, *, document_id: [])
        self.assertNotIn("secret", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
