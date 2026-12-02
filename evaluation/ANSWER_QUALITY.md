# Stage 3 — Generative RAG answer-quality evaluation

This benchmark calls the **existing** `generate_grounded_answer()` function through
`retrieve_relevant_chunks()`, using the Stage 2's **two authored documents and 16
labelled questions**. It does not index or expose documents uploaded to the app.
The benchmark creates temporary Chroma collections and writes locally under
`results/rag_eval/`, which is already ignored by Git.

**Prerequisites:** Stage 2 merged into `main`; `.env` configured for Ollama,
with `OPENAI_API_KEY=ollama`, `OPENAI_BASE_URL=http://localhost:11434/v1`,
and `RAG_LLM_MODEL=qwen2.5:3b`. The Ollama model must be running/available.

## Run (Windows CMD from repository root)

```cmd
.venv\Scripts\python.exe -m unittest discover -s tests -v
.venv\Scripts\python.exe -m scripts.evaluate_answers --ids sql01 sql02 ml01 ml_neg
```

This small smoke run includes two answerable queries with retrieved context,
a known retrieval false-negative (`sql02`) and an out-of-domain question.
Expect LLM calls **only** for cases where the retriever supplied a chunk.
No fixed success percentage is asserted; Qwen responses can vary.

After reviewing the smoke results, optionally run the full 16-case benchmark:

```cmd
.venv\Scripts\python.exe -m scripts.evaluate_answers --all --output results/rag_eval/answer_metrics_all.json --reviews results/rag_eval/answer_reviews_all.jsonl
```

The `--all` run can take time on CPU. The output contains generated responses
and the exact source excerpts supplied to the model. **Do not commit it without
reviewing for personal or sensitive content** if modifying the corpus later.

## Automatic metrics — what they DO and DO NOT mean

- **Negative abstention rate:** fraction of out-of-domain questions where the
  response is exactly the configured insufficient-evidence phrase.
- **Answerable answer rate:** fraction of answerable questions for which the
  system returned a non-abstaining answer. NOT factual correctness.
- **Citation-marker validity:** whether answered outputs use citation markers
  from the retrieved source positions `[1]`, `[2]`, etc. NOT claim support.
- **Gold-chunk citation alignment:** whether an answered positive query cites
  at least one retrieved chunk containing the independently labelled evidence
  span. NOT faithfulness.
- **Generation failures:** count of model/API/citation exceptions. Raw provider
  exception messages are not saved to reports.

For a negative question with no retrieved evidence, the code deliberately
skips the LLM and abstains. That is a retriever-level guardrail, not proof
that the LLM itself can safely reject out-of-domain requests.

## Human faithfulness and factual accuracy review

Open `results/rag_eval/answer_metrics.json` (or `answer_metrics_all.json`).
For each non-abstaining generated answer, inspect `answer` together with
`retrieved_sources[].text_sent_to_llm` and `reference_evidence`.

Use the corresponding `answer_reviews.jsonl` template. For each question ID,
set the following values to **true**, **false**, or **null** (if not yet
reviewed or not determinable), without changing the ID:

- `faithful_to_retrieved_context`: every material factual claim is supported
  by the supplied excerpts; a plausible but unsupported assertion is false.
- `answers_question_correctly`: answers the question accurately and completely
  enough compared with the gold reference and manual domain judgment.
- `citations_support_claims`: cited source markers actually support the
  specific claims attached to them, not just point to an existing chunk.

Record uncertainty in `notes`. Review a sample independently where possible;
manual grading is subjective, and this small authored set is not a production
performance estimate. Note that `reference_evidence` is a supporting source
passage, NOT a precomputed reference answer string.

After manual editing, run:

```cmd
.venv\Scripts\python.exe -m scripts.summarize_answer_reviews
```

For a full-set report:

```cmd
.venv\Scripts\python.exe -m scripts.summarize_answer_reviews --report results/rag_eval/answer_metrics_all.json --reviews results/rag_eval/answer_reviews_all.jsonl
```

The summary reports labelled denominators and passes **only among reviewed
answers**; unreviewed values remain `null`. Never report these rates as if
LLM faithfulness had been automatically proven.

## Limitations

The dataset is manually authored and small. Two answerable questions were
previously blocked by the `0.35` similarity threshold despite having gold
chunks ranked first unfiltered. Keep the threshold unchanged during this
stage. Evaluation-time generated answers and their manual labels must not
be used to silently optimize the same benchmark. Prompt injection,
multilingual handling, robustness, calibration, privacy, and performance
on independent documents require separate future tests.
