# Stage 8 — Containerized Demo and Deployment Preflight

This provides a reproducible **container entry point**, not a production-ready public service.
It has **no authentication, rate limiting, user quotas, per-user deletion/retention policy, or formal multi-tenant isolation**. Uploaded document chunks persist in the local Chroma store. **Do not accept sensitive documents or expose the app as an unrestricted public upload service.** Use a controlled/private demo and non-sensitive test files.

## Local baseline (Windows CMD)

```bat
.venv\Scripts\python.exe -m pip check
.venv\Scripts\python.exe -m unittest discover -s tests -q
.venv\Scripts\python.exe -m scripts.deployment_preflight
.venv\Scripts\python.exe -m streamlit run app\streamlit_app.py
```

The default Extractive mode does not require an LLM endpoint. To verify the configured Generative/Agent endpoint before starting a controlled *hosted* demo, run:

```bat
.venv\Scripts\python.exe -m scripts.deployment_preflight --hosted --require-llm
```

This intentionally **fails** if the `.env` still points to a local Ollama server or uses placeholder credentials. The preflight does not make network calls, attempt LLM inference, or prove that a secret is valid. Never paste `.env` contents into an issue, PR, or chat.

## Build and run with Docker (optional)

Docker Desktop must be installed and running. The full Torch/Transformers stack is large and may require several GB of image/disk space and ample RAM; this build has **not** been validated on an actual Docker host in Stage 8.

```bat
docker build -t rag-document-assistant:local .
docker run --rm -p 8501:8501 --env-file .env -v rag-demo-data:/app/data rag-document-assistant:local
```

Open `http://localhost:8501`; Streamlit health endpoint: `http://localhost:8501/_stcore/health`. A 200 response indicates liveness **only**; it does not confirm embedding model download, Chroma access, LLM connectivity, or tool-calling correctness.

The application stores upload files and Chroma data under `/app/data`. A named volume keeps these files between runs; remove it only when you intend to delete that local demo data. The current app does **not** implement automatic cleanup or reliable multi-user isolation. For a privacy-sensitive demo, omit `-v rag-demo-data:/app/data` for ephemeral container storage (files remain until the container is removed).

**Local Ollama from Docker:** `http://localhost:11434/v1` refers to the **container**, not the Windows host. For Docker Desktop, use `http://host.docker.internal:11434/v1` if Ollama is reachable from the container, subject to your host's networking configuration. Do not expose an unauthenticated Ollama server publicly.

## Hosted deployment (e.g. Render Docker web service)

1. Use a private, access-controlled demo first. Do **not** market this project as a hardened public document-upload service.
2. Select the repository and Docker deployment mode. The repository's `Dockerfile` installs the application's pinned Python requirements.
3. Set `PORT` as supplied by the platform (Render generally defaults to 10000) and launch through `python -m scripts.serve_streamlit`. That entry point binds to `0.0.0.0:$PORT`.
4. Configure `OPENAI_API_KEY` and `RAG_LLM_MODEL` using the host's **secret/environment variable settings**, not in Git. For an OpenAI-hosted model, leave `OPENAI_BASE_URL` unset; for other OpenAI-compatible providers, use their verified **HTTPS** API endpoint and supported model.
5. Set the health check path to `/_stcore/health`. Remember that health ≠ readiness.
6. Budget for large Python/ML dependencies, model cache and first-request embedding downloads. Small free instances may fail builds or run out of memory. Check resource limits before selecting a plan.
7. Consider whether you need a persistent disk for `/app/data`. Without one, indexed documents may disappear on restart; with one, data persists without a built-in retention policy. Neither option solves multi-user security.
8. Check the service's **runtime logs and live smoke tests** using a non-sensitive demo document. Test extractive mode first, then Generative/Agent, citations, abstention, and observed metrics.

**Important:** A local Ollama endpoint at `http://localhost:11434/v1` will not connect to Ollama running on your own PC from a hosted container. An accessible remote inference provider/service is required for hosted Generative/Agent modes. Using a third-party endpoint can send user questions and retrieved document excerpts outside your machine, potentially incur costs, and require explicit consent/authorization for the content.

## Deployment limitations / go-live checklist

- [ ] Private or otherwise access-controlled demo, using only non-sensitive documents
- [ ] No secrets or personal files committed or included in Docker build context
- [ ] Python CI green; local tests pass
- [ ] Deployment preflight passes for the intended endpoint
- [ ] Docker image can actually build and run on the chosen host (not established by static unit tests)
- [ ] Streamlit health responds and end-to-end manual smoke tests pass
- [ ] Memory, disk, model download and cost are acceptable
- [ ] Upload storage, retention, access controls and resource limits addressed before public use
- [ ] Error handling and logging checked for unintended sensitive data

This stage adds packaging and basic configuration validation. It does **not** provide a deployed URL or certify production security.
