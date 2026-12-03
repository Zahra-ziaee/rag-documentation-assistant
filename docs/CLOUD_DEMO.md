# Stage 9 — Controlled Streamlit Cloud demo (candidate, not yet deployed)

This path keeps the established local Ollama and Docker entry points intact.
Use `app/streamlit_cloud.py` as the **cloud entrypoint**; it forces hosted
safety checks regardless of a missing hosted-mode environment flag.

## Requirements and credentials

- Select Python **3.12** in Streamlit Community Cloud settings.
- Repository: `Zahra-ziaee/rag-documentation-assistant`
- Branch: `feat/hosted-demo-stage9` for preview (switch to `main` after merging).
- Main file path: `app/streamlit_cloud.py`
- Dependency file: `app/requirements.txt` (CPU-only PyTorch/TorchVision).
- Supply *top-level* Streamlit Secrets based on `.streamlit/secrets.toml.example`.
  Do not commit `.streamlit/secrets.toml`, `.env`, or API credentials.
- Choose an HTTPS OpenAI-compatible provider and a model that supports OpenAI
  Chat Completions **tools** with `tool_choice="required"` for Agent mode. A
  text-only endpoint may work for Generative mode but fail for the Agent.
- Do not use a local Ollama URL or `host.docker.internal` in the cloud.

## Safeguards and limitations

The hosted entrypoint checks required LLM settings and a private access code
(minimum 12 ASCII characters). The UI uses a constant-time access-code check before
revealing the application. This is a **low-assurance sharing gate**, NOT
production authentication. Share the access code privately only with trusted
reviewers; do not publicly publish it with the app link.

Per browser session the UI limits usage to **one document <= 2 MiB** and
**five questions <= 400 characters each**. The hosted uploader also sets a
per-widget size limit; server-side size validation remains in place. These counters reset with a new
session/browser and are **not a global quota or cost-control mechanism**.
Use provider-side budgets/rate limits and assume the code can be guessed,
shared or bypassed by opening new sessions. Never expose a billable API key
without provider-side spending controls.

The original uploaded file is removed on a best-effort basis after indexing,
but the **Chroma vector database persists document chunks on server disk**;
there is no automatic expiration, user account isolation, deletion workflow,
or guaranteed retention policy. Restrict demonstrations to synthetic,
non-sensitive documents. Avoid real private/proprietary files. Disk is ephemeral
in Community Cloud, but do not assume immediate or guaranteed erasure.

This demo is resource-sensitive: local loaded-container memory was measured at
~538 MiB after a sample Agent run, and the Docker image occupied ~5.11 GiB on
disk. Hosting resource limits are variable. The Cloud deploy and actual API
calls must be separately tested; nothing in this change proves a live hosted
service is available or production secure.

## Verification order

1. Run local unit tests and `pip check` in the existing Windows `.venv`.
2. Verify `.streamlit/secrets.toml` is ignored before entering credentials.
3. Set a provider budget or hard usage cap; verify API/model tool calling.
4. Deploy the branch with the above entrypoint and top-level Secrets.
5. Use the private access code, upload `examples/sql_demo.txt`, and ask:
   `What does GROUP BY do in SQL?` in Agent mode.
6. Confirm `search_current_document` was called and the response cites `[1]`.
7. Confirm an irrelevant question abstains; inspect app resource usage and
   provider costs. Do not claim online deployment before this succeeds.

## Local smoke using the guarded UI

Set `RAG_HOSTED_DEMO=1` plus an HTTPS endpoint, a model name, a real private API
key, and a long `RAG_DEMO_ACCESS_CODE` in your process environment. Then run
`streamlit run app/streamlit_app.py`. This changes only the UI for that process;
ordinary local Ollama runs without `RAG_HOSTED_DEMO` retain previous behavior.
