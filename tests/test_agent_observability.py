"""Deterministic, content-free observability tests; no Ollama or network."""

import json
import os
import sys
import types
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from src.agent_observability import AgentRunMetrics, emit_agent_metrics
from src.doc_agent import run_document_agent
from src.llm_answer import INSUFFICIENT_EVIDENCE
from test_doc_agent import FakeClient, FakeStateGraph, fake_tool_message

DOC_ID = "a" * 32


class TestMetricsUnit(unittest.TestCase):
    def test_records_bounded_stage_times_and_counts(self):
        readings = iter([0.0, 0.1, 0.3, 0.35, 0.4, 0.8]).__next__
        metrics = AgentRunMetrics(clock=readings)
        with metrics.measure("planning"):
            pass
        with metrics.measure("retrieval"):
            pass
        metrics.searched(3)
        summary = metrics.summary(status="answered")
        self.assertEqual(summary["total_ms"], 800.0)
        self.assertEqual(summary["planning_ms"], 200.0)
        self.assertEqual(summary["retrieval_ms"], 50.0)
        self.assertEqual(summary["generation_ms"], 0.0)
        self.assertEqual(summary["retrieved_chunks"], 3)
        self.assertEqual(summary["tool_calls"], 1)

    def test_stage_duration_recorded_even_on_error(self):
        metrics = AgentRunMetrics(clock=iter([0., .1, .2, .3]).__next__)
        with self.assertRaisesRegex(ValueError, "bad"):
            with metrics.measure("generation"):
                raise ValueError("bad")
        self.assertEqual(metrics.summary(status="generation_error")["generation_ms"], 100)

    def test_negative_duration_clamped_to_zero(self):
        metrics = AgentRunMetrics(clock=iter([10., 9., 8., 7.]).__next__)
        with metrics.measure("planning"):
            pass
        summary = metrics.summary(status="abstained")
        self.assertEqual(summary["planning_ms"], 0)
        self.assertEqual(summary["total_ms"], 0)

    def test_rejects_unexpected_stage_and_status(self):
        metrics = AgentRunMetrics(clock=lambda: 0.0)
        with self.assertRaises(ValueError):
            with metrics.measure("prompt_content"):
                pass
        with self.assertRaises(ValueError):
            metrics.summary(status="PRIVATE_DOCUMENT_CONTENT")

    def test_rejects_invalid_chunk_count(self):
        metrics = AgentRunMetrics(clock=lambda: 0.0)
        for count in (-1, "4", None):
            with self.subTest(count=count), self.assertRaises(ValueError):
                metrics.searched(count)

    def test_default_logging_disabled(self):
        metrics = AgentRunMetrics(clock=lambda: 1.0)
        with patch.dict(os.environ, {"RAG_AGENT_METRICS_LOG": "0"}):
            with patch("src.agent_observability._LOGGER") as logger:
                emit_agent_metrics(metrics.summary(status="answered"))
                logger.info.assert_not_called()

    def test_opt_in_logs_only_aggregate_fields(self):
        metrics = AgentRunMetrics(clock=lambda: 1.0)
        summary = metrics.summary(status="abstained")
        with patch.dict(os.environ, {"RAG_AGENT_METRICS_LOG": "1"}):
            with patch("src.agent_observability._LOGGER") as logger:
                emit_agent_metrics(summary)
        logged = logger.info.call_args.args[1]
        self.assertEqual(json.loads(logged), summary)
        for prohibited in ("question", "document_id", "search_query", "excerpt", "answer"):
            self.assertNotIn(prohibited, logged)

    def test_refuses_wrong_type_or_content_in_numeric_fields(self):
        metrics = AgentRunMetrics(clock=lambda: 1.0)
        with patch.dict(os.environ, {"RAG_AGENT_METRICS_LOG": "1"}):
            with patch("src.agent_observability._LOGGER") as logger:
                for key, value in (("total_ms", "PRIVATE_DATA"),
                                   ("planning_ms", float("nan")),
                                   ("tool_calls", "1"),
                                   ("tool_calls", 2)):
                    with self.subTest(key=key, value=value):
                        data = metrics.summary(status="answered")
                        data[key] = value
                        with self.assertRaises(ValueError):
                            emit_agent_metrics(data)
                logger.info.assert_not_called()

    def test_refuses_unapproved_log_fields(self):
        metrics = AgentRunMetrics(clock=lambda: 1.0)
        data = metrics.summary(status="answered")
        data["question"] = "SENSITIVE_USER_CONTENT"
        with patch.dict(os.environ, {"RAG_AGENT_METRICS_LOG": "1"}):
            with patch("src.agent_observability._LOGGER") as logger:
                with self.assertRaises(ValueError):
                    emit_agent_metrics(data)
                logger.info.assert_not_called()


class TestAgentMetricFlow(unittest.TestCase):
    def setUp(self):
        graph = types.ModuleType("langgraph.graph")
        graph.StateGraph, graph.START, graph.END = FakeStateGraph, "START", "END"
        parent = types.ModuleType("langgraph")
        parent.graph = graph
        self.modules = patch.dict(sys.modules, {"langgraph": parent, "langgraph.graph": graph})
        self.modules.start()
        self.addCleanup(self.modules.stop)

    def test_answered_request_has_three_stage_metrics(self):
        document = SimpleNamespace(page_content="TOP SECRET DOCUMENT EXCERPT", metadata={})
        result = run_document_agent(
            "SENSITIVE_USER_QUESTION", document_id=DOC_ID,
            client=FakeClient(fake_tool_message()),
            retriever=lambda query, *, document_id: [document],
            generator=lambda question, documents: "Answer [1]",
        )
        telemetry = result["agent_metrics"]
        self.assertEqual(telemetry["status"], "answered")
        self.assertEqual(telemetry["tool_calls"], 1)
        self.assertEqual(telemetry["retrieved_chunks"], 1)
        self.assertTrue(all(telemetry[key] >= 0 for key in (
            "total_ms", "planning_ms", "retrieval_ms", "generation_ms")))
        self.assertNotIn("TOP SECRET", str(telemetry))
        self.assertNotIn("SENSITIVE_USER", str(telemetry))
        self.assertNotIn(DOC_ID, str(telemetry))

    def test_empty_evidence_has_abstention_and_zero_generation(self):
        result = run_document_agent(
            "Unknown question", document_id=DOC_ID,
            client=FakeClient(fake_tool_message()),
            retriever=lambda query, *, document_id: [],
            generator=lambda *args: self.fail("No generation expected"),
        )
        self.assertEqual(result["answer"], INSUFFICIENT_EVIDENCE)
        self.assertEqual(result["agent_metrics"]["status"], "abstained")
        self.assertEqual(result["agent_metrics"]["generation_ms"], 0)
        self.assertEqual(result["agent_metrics"]["tool_calls"], 1)

    def test_unauthorized_tool_abstains_without_search(self):
        result = run_document_agent(
            "Question", document_id=DOC_ID,
            client=FakeClient(fake_tool_message(name="delete_document")),
            retriever=lambda *args, **kwargs: self.fail("Forbidden retrieval"),
        )
        self.assertFalse(result["tool_called"])
        self.assertEqual(result["agent_metrics"]["tool_calls"], 0)
        self.assertEqual(result["agent_metrics"]["status"], "abstained")

    def test_backend_error_logged_only_as_safe_status(self):
        with patch.dict(os.environ, {"RAG_AGENT_METRICS_LOG": "1"}):
            with patch("src.agent_observability._LOGGER") as logger:
                with self.assertRaisesRegex(RuntimeError, "document search failed"):
                    run_document_agent(
                        "SENSITIVE_QUESTION", document_id=DOC_ID,
                        client=FakeClient(fake_tool_message()),
                        retriever=lambda query, *, document_id: (_ for _ in ()).throw(
                            RuntimeError("DATABASE_PASSWORD=secret")),
                    )
        log = logger.info.call_args.args[1]
        self.assertEqual(json.loads(log)["status"], "retrieval_error")
        self.assertEqual(json.loads(log)["tool_calls"], 1)
        self.assertNotIn("DATABASE_PASSWORD", log)
        self.assertNotIn("SENSITIVE_QUESTION", log)


if __name__ == "__main__":
    unittest.main()
