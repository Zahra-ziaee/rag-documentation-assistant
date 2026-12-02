# Stage 7 — Minimal local Agent Observability

## Purpose

Measure execution behavior of the bounded LangGraph agent without adding
external monitoring services or exposing private document content.

## Available fields

| Field | Meaning |
| --- | --- |
| `total_ms` | Wall-clock elapsed time for one agent request, measured with a monotonic clock |
| `planning_ms` | Time inside the model's tool-planning request |
| `retrieval_ms` | Time inside the current-document search tool |
| `generation_ms` | Time inside the grounded answer generator (including its optional citation retry) |
| `tool_calls` | Number of executed document searches (0 or 1) |
| `retrieved_chunks` | Number of excerpts returned by the search tool |
| `status` | Fixed outcome: `answered`, `abstained`, `planning_error`, `retrieval_error`, or `generation_error` |

### Use locally

1. Start Ollama with `qwen2.5:3b` available and configure your private `.env`.
2. Launch `streamlit run app/streamlit_app.py`, upload a document, select **Agent (LangGraph)**, and ask a question.
3. Expand **Agent execution metrics (no document content)** beneath the answer.
4. Optionally add `RAG_AGENT_METRICS_LOG=1` to `.env` for minimal structured Python log events (requires configuring a Python logging handler at INFO level).

Windows CMD checks:

```bat
.venv\Scripts\python.exe -m pip check
.venv\Scripts\python.exe -m unittest discover -s tests -q
.venv\Scripts\python.exe -m unittest discover -s tests -p test_agent_observability.py -v
```

## Privacy and limitations

- Metrics are per-request and in-memory; no document-specific identifiers, text, file names, or search queries are included.
- Optional logs are disabled by default. Even if enabled, only a fixed allowlist of aggregate fields and status values is serialized; logging infrastructure is operated by the deployer.
- Measured times contain local overhead, can vary by machine, and are not guarantees or service-level objectives.
- A failing run raises a sanitized error to the UI; when logging is enabled, a content-free status can identify the failing stage. The UI currently displays metrics only for completed runs.
- These are local diagnostics, not authentication, distributed tracing, uptime monitoring, human semantic evaluation, or production-ready infrastructure.
- A model can still produce unsupported answers. Citation structure and retrieval counts do not prove faithfulness.
