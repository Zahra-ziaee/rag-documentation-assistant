"""Minimal content-free, per-request metrics for the bounded document agent.

Do NOT add document IDs, queries, excerpts, prompts, answer text, file names,
client exceptions, or model output to telemetry. Logging is opt-in.
"""

from __future__ import annotations

from contextlib import contextmanager
import json
import logging
from math import isfinite
import os
from time import perf_counter
from typing import Callable, Iterator


_LOGGER = logging.getLogger("rag.agent.metrics")
_STAGES = ("planning", "retrieval", "generation")
_STATUSES = {
    "answered", "abstained", "planning_error", "retrieval_error", "generation_error"
}


class AgentRunMetrics:
    """Only a fixed allowlist of aggregate measurements can leave this object."""

    def __init__(self, *, clock: Callable[[], float] = perf_counter) -> None:
        self._clock = clock
        self._started = clock()
        self._stage_ms = {stage: 0.0 for stage in _STAGES}
        self._retrieved_chunks = 0
        self._tool_calls = 0

    @contextmanager
    def measure(self, stage: str) -> Iterator[None]:
        if stage not in _STAGES:
            raise ValueError("Unrecognized agent stage")
        start = self._clock()
        try:
            yield
        finally:
            duration_ms = max(0.0, (self._clock() - start) * 1000.0)
            self._stage_ms[stage] += duration_ms

    def searched(self, retrieved_chunks: int) -> None:
        if not isinstance(retrieved_chunks, int) or retrieved_chunks < 0:
            raise ValueError("Invalid retrieved chunk count")
        self._tool_calls += 1
        self._retrieved_chunks = retrieved_chunks

    def summary(self, *, status: str) -> dict:
        if status not in _STATUSES:
            raise ValueError("Unrecognized agent status")
        return {
            "total_ms": round(max(0.0, (self._clock() - self._started) * 1000.0), 2),
            "planning_ms": round(self._stage_ms["planning"], 2),
            "retrieval_ms": round(self._stage_ms["retrieval"], 2),
            "generation_ms": round(self._stage_ms["generation"], 2),
            "tool_calls": self._tool_calls,
            "retrieved_chunks": self._retrieved_chunks,
            "status": status,
        }


def emit_agent_metrics(summary: dict) -> None:
    """Opt-in JSON event, with a second allowlist barrier for safe log output."""
    if os.getenv("RAG_AGENT_METRICS_LOG", "").lower() not in {"1", "true", "yes"}:
        return
    required = {"total_ms", "planning_ms", "retrieval_ms", "generation_ms",
                "tool_calls", "retrieved_chunks", "status"}
    if set(summary) != required or summary["status"] not in _STATUSES:
        raise ValueError("Metrics contain unsupported fields")
    for key in ("total_ms", "planning_ms", "retrieval_ms", "generation_ms"):
        value = summary[key]
        if type(value) not in (int, float) or not isfinite(value) or value < 0:
            raise ValueError("Invalid timing metric")
    for key in ("tool_calls", "retrieved_chunks"):
        if type(summary[key]) is not int or summary[key] < 0:
            raise ValueError("Invalid count metric")
    if summary["tool_calls"] > 1:
        raise ValueError("Agent exceeded bounded tool calls")
    _LOGGER.info("agent_metrics %s", json.dumps(summary, sort_keys=True))
