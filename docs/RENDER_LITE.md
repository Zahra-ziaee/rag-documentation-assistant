# Lightweight Render Demo

## Architecture

This optional deployment path reduces computational resource
requirements while preserving the core RAG and agent capabilities.

| Component | Original Version | Lightweight Version |
|---|---|---|
| Embeddings | Sentence Transformers / PyTorch | FastEmbed / ONNX Runtime |
| Vector Search | ChromaDB | NumPy Exact Cosine Similarity |
| Embedding Dimensions | 384 | 384 |
| LLM | Ollama or Hosted LLM | Gemini |
| Agent | LangGraph | LangGraph |
| Interface | Streamlit | Streamlit |

The original local architecture remains available, including PDF
support, ChromaDB and Ollama.

## Resource Controls and Security

- CPU-based ONNX embedding inference.
- Single-threaded embedding execution with small batches.
- Shared embedding model without cached user document content.
- Session-local in-memory vector index.
- UTF-8 TXT and Markdown support.
- Maximum document size: 24 KiB.
- Maximum chunks per document: 32.
- Maximum uploads per session: 1.
- Maximum questions per session: 5.
- Maximum question length: 400 characters.
- Private demo access code.
- No API credentials stored in the repository or Docker image.

Session limits are not global quotas or production authentication.
Use only synthetic or non-sensitive documents.

Generative and agent modes send questions and retrieved excerpts
to the configured external LLM provider.

## Retrieval Evaluation

The lightweight backend uses a provisional cosine similarity
threshold of 0.35.

Run the labelled retrieval benchmark:

```bat
"%TEMP%\rag-fastembed-probe\Scripts\python.exe" -m pip install -r requirements-render.txt
"%TEMP%\rag-fastembed-probe\Scripts\python.exe" -m pip check
"%TEMP%\rag-fastembed-probe\Scripts\python.exe" -m scripts.evaluate_render_retrieval
```

Results are saved separately from the original retrieval benchmark.

## Docker and Render

Build the lightweight Docker image:

```bat
docker build -f Dockerfile.render -t rag-render-lite:local .
```

The public embedding model is downloaded and validated during
the Docker build. No LLM credentials are required at build time.

The container runs as a non-root user and uses the validated
host-provided PORT environment variable.

### Render Configuration

| Setting | Value |
|---|---|
| Service Type | Web Service |
| Runtime | Docker |
| Dockerfile Path | ./Dockerfile.render |
| Instance Type | Free |
| Health Check Path | /_stcore/health |

Configure the following variables securely through Render:

- OPENAI_API_KEY
- OPENAI_BASE_URL
- RAG_LLM_MODEL
- RAG_DEMO_ACCESS_CODE

Never commit actual API credentials or access codes.

## Local Validation Results

### Automated Testing

- All 119 automated tests passed.
- Dependency compatibility check passed.
- Lightweight Docker image built successfully.

### Retrieval Quality

Both retrieval backends were evaluated on the same labelled
benchmark containing 14 answerable and 2 unanswerable questions.

| Metric | Original Backend | Lightweight Backend |
|---|---:|---:|
| Recall@1 | 0.8571 | 0.8571 |
| Recall@3 | 0.8571 | 0.8571 |
| Recall@4 | 0.8571 | 0.8571 |
| Hit@4 | 0.8571 | 0.8571 |
| MRR | 0.8571 | 0.8571 |
| Negative Abstention Rate | 1.0000 | 1.0000 |

No degradation in aggregate retrieval metrics was observed
on this small, authored benchmark.

### Resource Optimization

| Metric | Original Version | Lightweight Version |
|---|---:|---:|
| Docker image disk usage | 5.11 GB | 1.24 GB |
| Observed post-query memory usage | 538.2 MiB | 284.8 MiB |

- Docker image disk usage reduction: 75.73%.
- Observed post-query memory reduction: 47.08%.
- Lightweight container memory limit: 512 MiB.
- Additional swap: disabled.

### Stress Testing

- A synthetic document near the permitted upload limit
  was processed successfully.
- An additional browser session was tested.
- Post-stress-test memory usage: 284.9 MiB.
- Peak cgroup memory usage: 489.69 MiB.
- Memory limit events: 0.
- Out-of-memory events: 0.
- OOM kills: 0.

### Functional Validation

- Extractive RAG: passed.
- Generative RAG with Gemini: passed.
- LangGraph Agent: passed.
- Source citation checks: passed.
- Out-of-document question abstention: passed.
- Container health check: passed.

## Limitations

- The retrieval benchmark is small and does not establish
  production-level generalization.
- Memory measurements are specific to the tested workloads.
- Peak memory remains close to the 512 MiB limit.
- Sustained concurrent workloads require further validation.
- Session-level controls are not production security guarantees.
- Direct cloud CPU and memory measurements are unavailable on the Free plan.
- Free hosting instances may sleep or restart.

## Cloud Deployment Validation

- Render Free deployment: successful.
- Live demo: https://rag-documentation-assistant-bdes.onrender.com
- Extractive, Generative and LangGraph modes: passed.
- Out-of-document question abstention: passed.
- Observed online Agent response time: 4.570 seconds (single request).
- Direct cloud CPU and memory metrics unavailable on the Free plan.
