# Stage 6 — Adversarial and failure-mode regression tests

This stage extends the deterministic offline test suite around the bounded
LangGraph document agent. It exercises **software invariants**, not real-world
model robustness or a certified security boundary.

## What the tests cover

- Malformed tool argument JSON, non-object payloads, and non-string queries
  are rejected without dispatching a retrieval request.
- Tool requests for unapproved functions, extra document/collection parameters,
  or multiple simultaneous calls cannot change the active document or execute
  an unapproved tool.
- The 300-character search-query boundary is explicit; oversized user questions
  and malformed document identifiers are rejected before an LLM request.
- The only exposed planner tool is `search_current_document(query: str)`.
- Exceptions thrown by the document retriever or answer generator are wrapped
  in **sanitized UI-facing error messages**. The original Python exception is
  preserved as `__cause__` for debugging; do not dump tracebacks publicly.
- Retrieved excerpts are placed inside `<untrusted_excerpt>` delimiters and
  the system prompt explicitly warns not to treat them as instructions.
- Missing/invalid citation markers remain unacceptable after one retry.

## Reproduction on Windows

```cmd
.venv\Scripts\python.exe -m pip check
.venv\Scripts\python.exe -m unittest discover -s tests -q
.venv\Scripts\python.exe -m unittest discover -s tests -p test_doc_agent.py -v
```

The full CI workflow also runs the Stage 5 tests with the **real installed
LangGraph** while mocking LLM and retriever I/O. There is no need to run an
Ollama server or download model weights in CI.

## Important limitations

- Tests using fake LLM responses **cannot** establish resistance to indirect
  prompt injection. The model may still follow malicious instructions embedded
  in retrieved content. Human-reviewed adversarial evaluation is still needed.
- Source marker validation is **syntactic**, not a proof of factual grounding.
- Backend failures still raise errors; the change prevents raw backend messages
  from being displayed directly by the app's normal exception handler.
- The agent's document isolation also depends on the UI-supplied document ID,
  Chroma collection isolation, and retriever metadata filtering. It is not a
  substitute for multi-user authentication/authorization.
- Tests do not assess concurrency, data retention, remote execution, or
  production infrastructure.

The GitHub Actions workflow also updates `actions/checkout` to v5, using
the Node.js 24 runtime and addressing the earlier Node 20 deprecation warning.
The CI job remains on Windows with Python 3.12.
