# CI and offline LangGraph integration tests (Stage 5)

The `Python CI` workflow runs on pushes to `main`, pull requests targeting
`main`, and manually via **Actions > Python CI > Run workflow**.

## What the workflow checks

- Installs the pinned project dependencies on Windows with Python 3.12.
  Windows is intentionally used to match the verified local package setup.
- Runs `pip check` to detect dependency incompatibilities.
- Compiles the Python modules.
- Runs all `unittest` cases, including `test_agent_integration.py`.

The new integration tests use the **installed LangGraph `StateGraph`**, not a
fake graph. They exercise planning, routing, document-bound retrieval,
abstention, citation retries, and the `rag_chain.answer_question` adapter.
The planner, answer LLM, and retriever are replaced with deterministic fakes,
so the tests do **not** make network requests or download model weights.

## What CI does NOT prove

- It does not launch Ollama, download Qwen, or validate model reasoning.
- It does not run the benchmark requiring actual SentenceTransformers weights.
- It does not measure factual answer quality, production reliability, or
  security against all possible prompt injections.
- A green test check does not replace occasional local end-to-end smoke tests.

## Local commands (Windows CMD)

```bat
.venv\Scripts\python.exe -m pip check
.venv\Scripts\python.exe -m unittest discover -s tests -q
.venv\Scripts\python.exe -m unittest discover -s tests -p test_agent_integration.py -v
```

Keep `.env`, private documents, generated Chroma stores, and benchmark outputs
out of Git. The CI workflow intentionally requires no API key or GitHub secret.
