# RAG Technical Documentation Assistant

A **document-scoped retrieval assistant with an optional generative RAG mode**. Upload PDF, TXT, or Markdown files, index them with local embeddings, retrieve excerpts with source references, and optionally ask an OpenAI-compatible LLM to write an answer grounded in the retrieved context. **Extractive (offline) remains the default.**

This portfolio project demonstrates semantic retrieval, per-document isolation, safe upload handling, relevance-based abstention, citation-checked local generative answers, a **bounded LangGraph document-search agent**, and reproducible evaluation. It remains a **local research/portfolio prototype, not an autonomous agent or a production-ready service**.

---

## Stage 9 - Live Hosted RAG Demo

**[Live Demo on Render](https://rag-documentation-assistant-bdes.onrender.com)** (access code available on request).

- FastEmbed, ONNX Runtime and NumPy retrieval.
- Gemini integration and bounded LangGraph agent.
- 119 automated tests passing.
- 75.73% reduction in Docker image disk usage.
- 47.08% lower observed local post-query memory usage.
- Unchanged aggregate Recall@4 and MRR (0.8571) on the 16-question benchmark.
- Deployed and functionally verified on Render Free.

See [deployment details and limitations](docs/RENDER_LITE.md).

---

## Stage 8 — Containerized demo preparation (not production-ready)

A minimal Docker entry point, Streamlit health check, and offline deployment
configuration preflight are provided. See [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md)
for Windows commands, optional Docker instructions, hosted endpoint configuration,
resource warnings, and the security checklist. Hosted deployment was subsequently completed in Stage 9.
The app is not authenticated, has no upload quota or automatic document retention
controls, and is suitable only for controlled demos with non-sensitive documents.
A hosted server cannot use Ollama running on your personal `localhost`;
Generative and Agent modes need a reachable endpoint and careful privacy review.

---

## Optional Generative RAG (Stage 1)

The **default Extractive (offline)** mode still shows only retrieved excerpts and needs no API key.
For **Generative (LLM)** mode, the app sends your question and up to four relevant excerpts to
an OpenAI-compatible chat-completions endpoint. This may incur API charges and transmit
document content to a third party. Select this mode only for documents you are permitted to share.

1. Install project requirements in your Python environment as usual (`pip install -r requirements.txt`).
2. Copy `.env.example` to `.env` and set your chosen `OPENAI_API_KEY` and `RAG_LLM_MODEL`.
   For a hosted OpenAI endpoint, leave `OPENAI_BASE_URL` unset.
3. For **local Ollama** instead, run an Ollama server and pull the model you want, for example
   `ollama pull qwen2.5:3b`. Use these values in `.env`:

   ```dotenv
   OPENAI_API_KEY=ollama
   OPENAI_BASE_URL=http://localhost:11434/v1
   RAG_LLM_MODEL=qwen2.5:3b
   ```

4. Launch Streamlit from the repository root with `streamlit run app/streamlit_app.py`.
   Process a document, choose **Generative (LLM)**, then ask a question.

The same document-scoped Chroma retrieval and relevance threshold apply in both modes.
When no excerpt meets the threshold, the model is not called. The LLM is instructed to treat
retrieved text as untrusted and to cite source numbers `[1]`, `[2]`, etc. The code checks
citation **markers**, not factual faithfulness. A single citation-format retry is attempted when citations are missing or invalid; unsupported answers are not accepted automatically. Hallucinations and prompt injection remain
possible, so treat outputs as a research prototype and verify important answers against the
visible source excerpts. LLM request failures do not silently become fabricated answers.

**Available in Stage 4:** an optional, bounded LangGraph agent with one read-only
search tool scoped to the current document. **Not implemented:** autonomous
multi-tool workflows, independent large-scale human faithfulness evaluation,
production-grade document retention/deletion, and authenticated multi-user isolation.
Small labelled retrieval and answer-quality benchmarks are documented below; their
results must not be presented as production-level performance.

---

## Retrieval Evaluation (Stage 2 — labelled local benchmark)

This stage adds **a reproducible, human-authored, small-scale benchmark**, rather
than an unverified claim about retrieval quality. It tests the **same
thresholded `retrieve_relevant_chunks` function** used by the Streamlit app,
with the existing `RETRIEVAL_K=4` and `MIN_RELEVANCE_SCORE=0.35` defaults.

The committed `evaluation/corpus/` includes two original technical documents,
and `evaluation/questions.jsonl` includes **14 answerable** and **2 unanswerable**
questions. For each answerable question, `evidence` is a manually supplied,
exact text span in the source document, **not an answer generated by the model**.
The script maps that span to all chunk IDs containing the span after running
the project's actual chunker; it fails if the evidence disappears or is split
across chunk boundaries. This makes the reference reproducible with the
current chunk configuration.

Run from the repository root in Windows CMD:

```cmd
.venv\Scripts\python.exe -m unittest discover -s tests -v
.venv\Scripts\python.exe -m scripts.evaluate_retrieval
```

The second command uses the local embedding model and the real Chroma backend.
It may download the embedding model on first use; **Ollama and an LLM API key
are not needed**. The benchmark indexes into a fresh temporary Chroma
location so it does not search or modify personal documents previously
uploaded through Streamlit. Its JSON report is written to
`results/rag_eval/retrieval_metrics.json` (ignored by Git until intentionally
reviewed and shared).

**Metrics and interpretation:**

- **Recall@1 / @3 / @4:** fraction of labelled relevant chunk IDs retrieved in
  the first K results, averaged over answerable questions.
- **Hit@1 / @3 / @4:** fraction of answerable questions with at least one
  relevant chunk in the first K results.
- **MRR:** mean reciprocal rank of the first matching chunk, including zero
  when no gold chunk was retrieved within the thresholded top four.
- **Negative abstention rate:** fraction of the two unrelated questions that
  return **no chunks** from the retriever; this is *not* an LLM hallucination
  or answer-faithfulness metric.

Rankings are measured **after** the production cosine threshold and rerank, so
these numbers cannot be compared directly to unfiltered vector search
benchmarks. If overlap puts the same evidence in multiple chunks, all those
chunks count as relevant for Recall@K; Hit@K helps interpret this effect.
There is no statistically valid generalization claim based on only sixteen authored
examples. The model and threshold were **not adjusted** in response to these
retrieval-evaluation results. Generated-answer faithfulness is assessed separately
in Stage 3; that is not measured by retrieval Recall@K or MRR.

### Observed local retrieval benchmark (2026-12-02)

| Metric | Observed value |
|---|---:|
| Answerable questions | 14 |
| Negative questions | 2 |
| Recall@1 / Hit@1 | 0.8571 / 0.8571 |
| Recall@3 / Hit@3 | 0.8571 / 0.8571 |
| Recall@4 / Hit@4 | 0.8571 / 0.8571 |
| MRR | 0.8571 |
| Negative-query abstention | 2/2 (1.0000) |

**Failure analysis:** `sql02` (WHERE vs HAVING) and `ml03` (high PSI)
returned no results under the default similarity threshold of `0.35`.
A diagnostic *unfiltered* run ranked the correct chunk **first** for both
questions, with cosine similarities `0.2019` and `0.3256`, respectively.
The two negative queries' maximum unfiltered similarities were `0.0183`
and `0.0265`. This is evidence of threshold-related false negatives in this
small set, not a basis for choosing a new threshold from these same examples.

All metrics are descriptive for these 16 manually authored questions; they
do **not** establish performance on diverse unseen documents.

---

## Generative RAG Answer Quality Evaluation (Stage 3)

Stage 3 evaluates the **existing** source-grounded generation flow without
replacing the retriever or tuning its cosine threshold to this benchmark.
The answers were generated using local **Ollama + Qwen 2.5 3B** and the same
small synthetic documents and questions used for Stage 2.

### Reproduce locally (Windows CMD)

Configure local `.env` as explained in Stage 1. Run the deterministic unit
tests first, then answer checks:

```cmd
.venv\Scripts\python.exe -m unittest discover -s tests -v
.venv\Scripts\python.exe -m scripts.evaluate_answers --all --output results\rag_eval\answer_metrics_all.json --reviews results\rag_eval\answer_reviews_all.jsonl
```

The answer evaluator saves each answer **and the exact retrieved excerpts**
sent to the model. Outputs live in `results/rag_eval/` and are Git-ignored.
A local document corpus is used; this command does not index documents
uploaded to the Streamlit app. Generative model runs may vary between attempts.

A reviewer can inspect each generated answer against its evidence and record
`faithful_to_retrieved_context`, `answers_question_correctly`, and
`citations_support_claims` as `true`, `false`, or `null` in the review sheet.
For a chosen result file, summarize those review entries with:

```cmd
.venv\Scripts\python.exe -m scripts.summarize_answer_reviews --report results\rag_eval\answer_metrics_all.json --reviews results\rag_eval\answer_reviews_all.jsonl
```

### Observed local answer-quality benchmark (2026-12-02)

One **post-citation-retry** run produced the following results. This is a
**single descriptive run**, not a statistically established improvement:

| Metric | Observed value |
|---|---:|
| Questions: answerable / negative | 14 / 2 |
| Retriever-passed questions (LLM calls attempted) | 12 |
| Non-abstaining answers | 9 |
| Answerable answer rate | 9/14 (0.6429) |
| Generation failures | 1 (`ml05`: invalid citations) |
| Negative-query abstention | 2/2 (1.0000) |
| Valid citation **markers** among answers | 9/9 (1.0000) |
| Gold-evidence chunk cited among answered positives | 9/9 (1.0000) |
| Independent human faithfulness/correctness score | **Not measured** |

**Where the five answerable questions were lost:**

- `sql02` and `ml03`: the correct evidence was excluded by the `0.35`
  retrieval threshold.
- `ml01` and `ml04`: Qwen abstained despite retrieved evidence.
- `ml05`: answer generation failed due to invalid citation formatting,
  even with the one-time citation retry.

The citation retry does **not** invent or append citations. If an initial
answer has missing/invalid citation markers, the model gets one regeneration
attempt with a stronger formatting instruction. A second invalid response is
still counted as an error. Repeated full runs with Qwen varied: one run
before this change showed 3 generation errors and 8 answers; the observed
post-retry run showed 1 error and 9 answers. Because the model is variable
and the benchmark is small, this does **not** demonstrate a reliable
causal reduction in errors.

### AI-assisted qualitative review (provisional)

An AI-assisted review inspected all **nine** generated answers against the
retrieved excerpts. The suggested labels were then summarized by the
review script; they have **not** been established as independent human labels.

| Provisional review criterion | Suggested passes / reviewed answers |
|---|---:|
| Faithful to retrieved context | 9/9 (100%) |
| Answers the question correctly | 9/9 (100%) |
| Strict **per-claim** citation coverage | 8/9 (88.89%) |

The one claim-level citation-placement exception was `ml02`: the source
supports both the Pydantic-validation and HTTP-422 statements, but `[1]`
was written after the first statement instead of separately supporting the
second sentence. Structural citation validity (9/9) does **not** imply
sentence-level citation coverage, nor does either prove factual accuracy.

These rates are **conditional on the nine answers produced** and exclude the
five unanswered answerable questions. They must not be reported as overall
system accuracy or independently verified human-rated faithfulness.

### Limitations and next evaluation work

- The corpus and questions are small, manually authored, and synthetic;
  there is no held-out independent document set or uncertainty interval.
- Two of fourteen answerable questions were blocked by retrieval filtering;
  two other questions were answered with an abstention despite available context.
- Two negative examples provide only a weak check of unsupported-question
  behavior; no broad prompt-injection or adversarial test has been done.
- LLM citation-marker checks validate numbering rather than every claim's
  support. A model can still produce an inaccurate answer with a valid marker.
- The current `0.35` threshold was retained; optimize it only using a
  separate development set and evaluate on an untouched held-out set.
- Future work includes independent human annotation, broader and multilingual
  evaluation, latency/cost monitoring, and controlled repeated-run testing.

---

## Project Overview

Technical documents, README files, manuals, and project documentation can become long and difficult to search manually.

This project solves that problem by building a simple local documentation assistant.

The user can:

- Upload a PDF, TXT, or Markdown file
- Process the document into smaller chunks
- Generate local embeddings for each chunk
- Store the chunks inside a Chroma vector database
- Ask questions about the uploaded document
- Retrieve the most relevant chunks
- Display extractive excerpts by default, or opt in to an LLM-written answer with numbered source citations
- View retrieved sources, chunk IDs, and cosine similarity
- Search only the active uploaded document
- Abstain when no candidate exceeds the configured relevance threshold

Extractive mode requires no LLM API billing. It uses the local `sentence-transformers/all-MiniLM-L6-v2` embedding model. Generative mode requires a configured OpenAI-compatible endpoint, which may be a paid hosted API or local Ollama.

---

## What is RAG?

RAG stands for Retrieval-Augmented Generation.

In a generative RAG system, the retriever finds document context and an LLM generates an answer grounded in that context. This project supports both extractive and optional generative modes and includes a small quantitative retrieval benchmark. It includes a small Stage 3 AI-assisted, provisional answer-quality review, but not independent human-validated faithfulness, agent tooling, or autonomous orchestration.

Basic RAG workflow:

```text
User Document
   ↓
Document Loading
   ↓
Text Chunking
   ↓
Embedding Generation
   ↓
Vector Database Storage
   ↓
User Question
   ↓
Semantic Search / Retrieval
   ↓
Cosine Similarity Filter (threshold: 0.35)
   ↓
Extractive Excerpts OR Optional LLM Answer + Source References (or Abstention)
```

---

## Project Features

- PDF, TXT, and Markdown document upload
- Document loading with LangChain document loaders
- Text chunking with RecursiveCharacterTextSplitter
- Local embedding generation using SentenceTransformers
- Chroma vector database with a **separate collection per processed document**
- Retrieval limited to the **active document** in the Streamlit session
- Relevance filtering using cosine similarity (default threshold `0.35`)
- Extractive excerpts or an optional LLM-generated answer with citation marker validation, or explicit insufficient-evidence response
- Source display with file name, chunk ID, similarity score, and PDF page when available
- Upload validation: PDF/TXT/MD only, 20 MB maximum, collision-resistant filenames
- Streamlit user interface
- Lightweight automated unit tests, including mocked LLM generation checks
- Small, labelled offline retrieval benchmark with Recall@K, Hit@K, MRR and negative-query abstention
- Local Qwen/Ollama answer-quality evaluation, per-question evidence reports, and AI-assisted provisional review templates
- One retry for missing/invalid citation markers, with strict rejection if the retry still fails
- No hosted LLM billing required for extractive mode (or for a locally hosted Ollama model)

---

## App Preview

The Streamlit interface allows users to upload a technical document, process it into chunks, build a local vector database, ask questions, and view retrieved sources.

![RAG Documentation Assistant Demo](screenshots/rag_app_demo.png)

---

## Project Structure

```text
rag-documentation-assistant/
│
├── app/
│   └── streamlit_app.py
│
├── data/
│   ├── documents/
│   └── vectorstore/
│
├── screenshots/
│   └── rag_app_demo.png
│
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── document_loader.py
│   ├── document_scope.py
│   ├── text_splitter.py
│   ├── vector_store.py
│   ├── rag_chain.py
│   ├── llm_answer.py
│   ├── retrieval_metrics.py
│   └── answer_metrics.py
│
├── examples/
│   ├── python_demo.txt
│   └── sql_demo.txt
│
├── tests/
│   ├── test_document_scoping.py
│   ├── test_upload_safety.py
│   ├── test_llm_answer.py
│   ├── test_retrieval_metrics.py
│   └── test_answer_metrics.py
│
├── evaluation/
│   ├── corpus/                  # Two authored technical documents
│   ├── questions.jsonl         # Labelled questions and exact evidence spans
│   └── ANSWER_QUALITY.md      # Evaluation protocol and interpretation
├── scripts/
│   ├── __init__.py
│   ├── evaluate_retrieval.py   # Local retrieval benchmark
│   ├── evaluate_answers.py     # Local generative answer benchmark
│   └── summarize_answer_reviews.py  # Aggregate reviewed labels
├── .env.example
├── .gitignore
├── main.py
├── README.md
└── requirements.txt
```

---

## Architecture

```text
Uploaded Document
       ↓
document_loader.py
       ↓
text_splitter.py
       ↓
vector_store.py
       ↓
Document-Scoped Chroma Collection
       ↓
User Question
       ↓
Retrieve Candidates from Active Collection
       ↓
Compute Cosine Similarities + Apply Threshold
       ↓
rag_chain.py
       ↓
Extractive Excerpts or Optional Generated Answer + Sources, or Abstention
       ↓
Streamlit UI
```

---

## Technologies Used

- Python
- Streamlit
- LangChain Core / Text Splitters
- LangChain Community (document loaders; legacy dependency)
- LangChain Chroma
- LangChain HuggingFace
- ChromaDB
- SentenceTransformers
- HuggingFace Transformers
- PyPDF
- Python-dotenv
- OpenAI-compatible Python SDK (optional generative mode)
- Git
- GitHub

---

## Local Embeddings

This project uses the following local embedding model:

```text
sentence-transformers/all-MiniLM-L6-v2
```

The embedding model converts each document chunk into a numerical vector.

Similar meanings are placed close to each other in vector space. This allows the system to retrieve relevant document chunks even when the user's question does not use the exact same words as the document.

Example:

```text
Question: How do I run the project?
Relevant text: Use streamlit run app/streamlit_app.py
```

Even though the words are different, semantic retrieval can still find the relevant chunk.

---

## How It Works

### 1. Document Upload

Users upload a document through the Streamlit interface. Uploaded file names are sanitized for display, and storage filenames are randomized to prevent overwriting. The upload limit is 20 MB per file.

Supported file types:

```text
.pdf
.txt
.md
```

---

### 2. Document Loading

The project uses LangChain document loaders:

- `PyPDFLoader` for PDF files
- `TextLoader` for TXT and Markdown files

Each loaded document is stored with metadata such as:

```text
source
chunk_id
document_id
page (when provided by the PDF loader)
```

---

### 3. Text Chunking

Documents are split into smaller chunks using:

```text
RecursiveCharacterTextSplitter
```

Default chunk configuration:

```text
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
```

Chunking is important because long documents cannot be efficiently searched or passed into a retrieval system as one large block.

---

### 4. Vector Store Creation

Each chunk is embedded using local SentenceTransformer embeddings.

The chunks and their embeddings are stored in ChromaDB. **Every processed upload receives a new document ID and its own collection** (`doc_<32-character-uuid-hex>`). Retrieval requires this ID, so the current document cannot accidentally search a shared collection.

The vector database is saved locally under:

```text
data/vectorstore/
```

This folder is excluded from GitHub using `.gitignore`. Saved collections remain on disk until explicitly cleaned up; this demo does not automatically delete old collections.

---

### 5. Semantic Retrieval

When the user asks a question, the system retrieves the most relevant chunks using semantic similarity.

Default retrieval setting:

```text
RETRIEVAL_K = 4
```

This asks Chroma for up to four candidate chunks from the active document. The application then recomputes cosine similarity using the local embedding model and **keeps only candidates with similarity >= `MIN_RELEVANCE_SCORE` (default `0.35`)**. The cutoff is a heuristic, **not a confidence probability**; it can reject relevant text or accept unrelated text and should be calibrated with labelled examples.

---

### 6. Extractive and Optional Generative Answers

By default, the app displays up to three relevant retrieved excerpts and their sources.
When generative mode is selected, it passes only relevant retrieved chunks to the configured
LLM and requests a concise answer with numbered citations. If the model provides
missing or invalid citation markers, the code tries one regeneration with a stricter
citation-format instruction, and rejects a second invalid response. If no candidate
clears the retrieval threshold, the model is not contacted and the app abstains.

The answer includes:

- The most relevant retrieved information
- Source file name
- Chunk ID
- Cosine similarity score and PDF page when available
- Retrieved source previews

Example output:

```text
Based on the uploaded document, the most relevant information is:

From sample.txt, chunk 1:
This project is a RAG Technical Documentation Assistant...
```

---

## Example Usage

Example document content:

```text
This project is a RAG Technical Documentation Assistant.
It allows users to upload technical documents, split them into chunks, store embeddings in a vector database, and ask questions based on the uploaded content.
The system retrieves document excerpts using local embeddings and can optionally use an LLM to write a cited answer.
```

Example question:

```text
What does this project do?
```

Example answer:

```text
Based on the uploaded document, the most relevant information is:

From sample.txt, chunk 1:
This project is a RAG Technical Documentation Assistant. It allows users to upload technical documents, split them into chunks, store embeddings in a vector database, and ask questions based on the uploaded content.
```

---

## How to Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/Zahra-ziaee/rag-documentation-assistant.git
cd rag-documentation-assistant
```

### 2. Create and activate virtual environment

Recommended: Python 3.12 (64-bit) on Windows. Create a dedicated virtual environment.

Windows CMD:

```cmd
py -3.12 -m venv .venv
.venv\Scripts\activate.bat
```

Or, for PowerShell:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
```

If you have a compatible Python 3.12 executable on PATH but not the `py` launcher, use `python -m venv .venv`.

### 3. Install dependencies

```cmd
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pip check
```

`requirements.txt` lists the primary dependencies at versions used during this development. Pip resolves their transitive dependencies. `torch` and matching `torchvision` versions are pinned to avoid the Transformers image-processing import error seen during setup. The PyTorch installation can be large; initial model download also requires internet. A successful `pip check` does not replace running the application tests.

### 4. Run the Streamlit app

Recommended command:

```cmd
.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py --server.fileWatcherType none
```

The `--server.fileWatcherType none` option helps avoid unnecessary Streamlit watcher warnings caused by some Transformer-related modules.

---

## Running with a Test File

The repository includes `examples/python_demo.txt` and `examples/sql_demo.txt` for quick manual checks. You can also create a new test file:

```cmd
notepad sample.txt
```

Create `sample.txt` in Notepad (confirm creation if prompted), add this content, and save:

```text
This project is a RAG Technical Documentation Assistant.
It allows users to upload technical documents, split them into chunks, store embeddings in a vector database, and ask questions based on the uploaded content.
The system retrieves document excerpts using local embeddings and can optionally use an LLM to write a cited answer.
```

Then:

1. Open the Streamlit app
2. Upload `sample.txt`
3. Click `Process Document`
4. Ask:

```text
What does this project do?
```

---

## Tests and Validation

Run unit tests from the repository root:

```cmd
.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v
```

The expanded suite contains **39 tests** (25 existing through Stage 2, 12 Stage 3 evaluation tests, and 2 citation-retry tests), all reported passing in the local Windows project environment on 2026-12-02. It covers document-ID validation, cross-document isolation, cosine similarity, relevance and abstention, upload safety, structural LLM citation checks and retry logic, Recall@K, MRR, evaluation reports, and labelled-data validation. The unit tests use lightweight fakes for Chroma, embeddings, and LLM calls; **they are not a substitute for real local retrieval or generative benchmark runs**, reported separately above. CI and clean-environment installation remain future work.

The following two-document manual smoke test was performed using the real Streamlit app and the local embedding model:

| Active document | Question | Observed result |
|---|---|---|
| `python_demo.txt` | `How is a Python function defined?` | Excerpts sourced from the Python file |
| `sql_demo.txt` | `What does JOIN do?` | SQL source returned; cosine similarity **0.43** |
| `sql_demo.txt` | `What causes earthquakes?` | Abstained; no sources passed **0.35** |

These observations demonstrate the tested examples, not universal correctness or calibrated confidence. The same threshold should be checked with a larger labelled question set before production use.

## Document Scope and Safety Notes

- Every *processed upload* gets a new random document ID and a separate Chroma collection; the Streamlit session keeps track of the **current** document ID.
- Files with the same original name are saved under separate generated filenames, and only `.pdf`, `.txt`, `.md` up to 20 MB are accepted.
- The app is a **local demo**, not a secure multi-tenant service. A separate collection by itself is not authentication or access control.
- `data/documents/` and `data/vectorstore/` are local private artifacts and should remain Git-ignored. Processing new uploads does not delete old persisted data.

---

## Git Ignore Policy

The following are excluded from GitHub:

```text
.venv/
.env
data/documents/
data/vectorstore/
results/rag_eval/
__pycache__/
*.pyc
```

This prevents local environment files, uploaded documents, API keys, and vector database files from being committed.

---

## Environment Variables

This project includes:

```text
.env.example
```

The `.env.example` file documents both hosted OpenAI and local Ollama options for optional generation.

The actual `.env` file should not be committed to GitHub.

The extractive mode never reads or needs an LLM key. The generative mode uses the key,
model, and optional base URL from `.env` only when selected. Keep `.env` private.

---

## Current Status

Completed:

- Project structure
- Streamlit interface
- Document upload
- PDF/TXT/Markdown support
- Document loading
- Text chunking
- Local embedding generation
- Chroma vector store
- Semantic retrieval restricted to the currently active document
- Isolated per-document Chroma collections
- Heuristic cosine-similarity filtering and abstention (`0.35` default)
- Safe upload validation and collision-resistant storage names
- Extractive excerpts by default and opt-in LLM answers with citation marker validation
- Source display with similarity scores and optional PDF page numbers
- 119 automated tests passing locally
- Labelled local retrieval benchmark (16 original questions; observed Recall@1 = 0.8571 and MRR = 0.8571)
- Local Qwen 2.5 3B answer-quality benchmark with 9 generated answers out of 14 answerable questions in the observed post-retry run
- Provisional, AI-assisted review of answer faithfulness, correctness, and claim-level citation coverage
- Local no-hosted-API-cost extractive execution; local Ollama is an option for generative execution
- App screenshot in README

---

## Limitations

Generative LLM responses are optional. A **manual local Ollama + Qwen 2.5 3B**
smoke test successfully returned a cited `GROUP BY` answer from `sql_demo.txt`
on December 2, 2026, followed by small retrieval and answer-quality evaluations; Gemini was subsequently tested in Stage 9. The offline extractive
path remains available without API billing. Generated source markers are checked
for valid numbering, but this does not prove that the generated statements are
faithful to the source.

Current limitations:

- No independently validated large-scale answer-accuracy or faithfulness evaluation; AI-assisted review results are provisional
- Only one active document can be searched at a time (no multi-document question answering)
- No authentication or persistent user-level access control
- Saved per-document collections are not automatically cleaned up
- Relevance threshold is heuristic; false positives and false negatives are possible
- Unit tests mock Chroma and embeddings; real local smoke/benchmark runs exist but there is no clean-install CI or full deployed integration test yet
- `langchain-community` is a legacy/sunset dependency; its document loaders should eventually be migrated
- No advanced reranking
- LangGraph single-tool agent available locally; no multi-step planning or memory
- No FastAPI backend yet
- Limited-access hosted demo; not production-ready

---

## Future Improvements

Planned improvements:

- Add independent, blinded human answer review and broader held-out RAG evaluation beyond the current AI-assisted review
- Expand single-tool LangGraph agent to a multi-step, carefully evaluated workflow
- Add multi-document support
- Add conversation memory
- Expand retrieval benchmark to independent, more diverse documents and labelled questions
- Improve PDF page-level citations and chunk selection
- Add FastAPI backend
- Further optimize Docker resource usage
- Evaluate retrieval calibration, threshold sensitivity and confidence intervals on a larger labelled set
- Extend cloud deployment monitoring

---

## Key Takeaways

```text
RAG Technical Documentation Assistant | Python, Streamlit, LangChain, ChromaDB, SentenceTransformers

- Built a document-scoped semantic retrieval assistant with an optional, cited generative RAG mode for PDF, TXT and Markdown files.
- Isolated each processed document in its own Chroma collection and guarded against cross-document source leakage.
- Added heuristic cosine-similarity filtering with explicit abstention on unsupported queries.
- Added validated uploads, collision-resistant filenames, source attribution, and a labelled retrieval benchmark (Recall@1 0.8571; MRR 0.8571 on 14 answerable authored questions).
- Evaluated local Qwen 2.5 3B answer generation with citation retry, per-question evidence reports, and provisional AI-assisted response quality review (9 generated answers out of 14 answerable questions).
- Used local SentenceTransformer embeddings; extractive mode does not require OpenAI API billing.
```

---

## Document-scoped LangGraph agent (Stage 4, local MVP)

In addition to **Extractive (offline)** and **Generative (LLM)**, the Streamlit
UI now offers **Agent (LangGraph)**. This is a **bounded single-tool** workflow:

1. Qwen/Ollama receives the user question and can request the
   `search_current_document(query=...)` function using tool calling.
2. A LangGraph `StateGraph` executes **at most one** read-only semantic search,
   restricted to the active session's document ID (the model cannot change it).
3. If retrieved chunks pass the unchanged `0.35` threshold, the existing
   citation-checked `generate_grounded_answer()` generates the answer; otherwise
   the agent abstains without generating an answer.

The LLM-selected search query is displayed in the UI for inspection. This is
**not** a multi-agent system, autonomous web browser, conversational memory,
or a substitute for production authentication/authorization. Tool requests
with invalid arguments, extra parameters, or multiple calls fail closed.
Document text is untrusted; injection defenses and citation checks do not
guarantee semantic correctness. The selected LLM endpoint sees the question
and, if the tool retrieves evidence, the document snippets.

**Run locally (Windows CMD):**

```cmd
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pip check
.venv\Scripts\python.exe -m unittest discover -s tests -q
.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py --server.fileWatcherType none
```

In `.env`, use `OPENAI_API_KEY=ollama`,
`OPENAI_BASE_URL=http://localhost:11434/v1`, and `RAG_LLM_MODEL=qwen2.5:3b`
for local inference. No new API key is needed. The Ollama model must support
function/tool calling. In a failed tool planning call, the agent raises a safe
error rather than searching a different document. Evaluate local real-model
behavior separately: unit tests use mocks.

## Adversarial and failure-mode regression tests (Stage 6)

The Stage 6 regression suite exercises malformed tool calls, cross-document
argument injection, backend error redaction, and untrusted excerpt handling.
It also tests that model-selected searches cannot choose a collection or
trigger arbitrary tools. Retrieval and answer-generation failures return
sanitized errors in the Agent UI; their original exception causes remain
available for local debugging.

```cmd
.venv\Scripts\python.exe -m unittest discover -s tests -q
.venv\Scripts\python.exe -m unittest discover -s tests -p test_doc_agent.py -v
```

See [`docs/SECURITY_REGRESSION.md`](docs/SECURITY_REGRESSION.md) for what these
tests cover and, importantly, what they **do not** establish. Mocked attacks
and citation-marker checks cannot guarantee resistance to prompt injection
or factual faithfulness with arbitrary real-world documents.

## Author

Zahra Ziaee

Focus: Machine Learning, Data Science, Recommender Systems, MLOps, Forecasting, and Applied AI Systems

---

## Stage 7 — Agent Execution Metrics (local observability)

The optional LangGraph mode now reports **per-question aggregate diagnostics**:
planning, retrieval, generation, and total elapsed milliseconds; number of
read-only document-search tool invocations; number of retrieved chunks; and
an answered/abstained outcome. These appear in a collapsed **Agent execution
metrics** expander in Streamlit. The other RAG modes are unchanged.

Metrics are in-memory and measured with a monotonic clock. For optional local
Python log events, set `RAG_AGENT_METRICS_LOG=1` in your private `.env`.
The logging event contains **only** the named numeric fields and a fixed status
label, including safe failure-stage labels; it never includes questions, source
text, document IDs, model prompts, search terms, answers, or exception messages.
Logging is disabled by default. See `docs/OBSERVABILITY.md` for reproduction,
security considerations, and limitations. These metrics are not a production
monitoring system and do not measure semantic answer quality.
