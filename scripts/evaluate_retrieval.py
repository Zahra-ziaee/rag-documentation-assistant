r"""Run labelled retrieval evaluation against the SAME retrieval path as Streamlit.

Usage from repo root:
    .venv\Scripts\python.exe -m scripts.evaluate_retrieval

This indexes only the committed evaluation documents into a temporary Chroma
location. No Ollama/OpenAI calls or external API keys are needed. The local
embedding model can be downloaded on first use.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from src.retrieval_metrics import aggregate_results, evaluate_ranking

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "evaluation" / "questions.jsonl"
DEFAULT_OUTPUT = ROOT / "results" / "rag_eval" / "retrieval_metrics.json"
K_VALUES = (1, 3, 4)


def load_examples(path: Path) -> list[dict]:
    """Validate human-labelled examples; never infer gold from retriever output."""
    if not path.is_file():
        raise FileNotFoundError(f"Evaluation examples missing: {path}")
    examples = []
    used_ids = set()
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            entry = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON at line {line_no}") from exc
        if not isinstance(entry, dict):
            raise ValueError(f"Line {line_no} must contain a JSON object.")
        required = {"id", "document", "question", "answerable", "evidence"}
        if not required.issubset(entry):
            raise ValueError(f"Line {line_no} missing {sorted(required - entry.keys())}")
        if not isinstance(entry["id"], str) or not entry["id"].strip() or entry["id"] in used_ids:
            raise ValueError(f"Line {line_no} has an empty or duplicate id.")
        if not isinstance(entry["question"], str) or not entry["question"].strip():
            raise ValueError(f"Line {line_no} has an empty question.")
        if not isinstance(entry["document"], str) or Path(entry["document"]).name != entry["document"]:
            raise ValueError(f"Line {line_no} needs a plain document filename.")
        if not isinstance(entry["answerable"], bool):
            raise ValueError(f"Line {line_no} answerable must be boolean.")
        if entry["answerable"]:
            if not isinstance(entry["evidence"], str) or len(entry["evidence"].strip()) < 15:
                raise ValueError(f"Line {line_no} needs a labelled evidence span.")
        elif entry["evidence"] is not None:
            raise ValueError(f"Line {line_no}: unanswerable example must have null evidence.")
        used_ids.add(entry["id"])
        examples.append(entry)
    if not examples or not any(e["answerable"] for e in examples):
        raise ValueError("Dataset must include at least one answerable question.")
    return examples


def relevant_chunk_ids(chunks: list, evidence: str) -> set[int]:
    """Map independently authored exact evidence text to chunk IDs.

    The labelled span must occur contiguously in one or more split chunks.
    We fail rather than silently accepting a missing or split gold passage.
    """
    relevant = {int(doc.metadata["chunk_id"]) for doc in chunks if evidence in doc.page_content}
    if not relevant:
        raise ValueError(f"Gold evidence is missing from any chunk: {evidence[:90]!r}")
    return relevant


def run_evaluation(examples: list[dict]) -> dict:
    # Heavy ML/Chroma imports are delayed so metric unit tests stay lightweight.
    from src.config import EMBEDDING_MODEL, MIN_RELEVANCE_SCORE, RETRIEVAL_K
    from src.document_loader import load_document
    from src.document_scope import new_document_id
    from src.text_splitter import split_documents
    from src import vector_store

    if max(K_VALUES) > RETRIEVAL_K:
        raise ValueError("Requested K is above the production retriever candidate limit.")
    grouped = {}
    for example in examples:
        grouped.setdefault(example["document"], []).append(example)

    rows = []
    with TemporaryDirectory(prefix="rag_retrieval_eval_", ignore_cleanup_errors=True) as temporary:
        # Do not touch the live data/vectorstore used by the Streamlit app.
        with patch.object(vector_store, "VECTORSTORE_DIR", Path(temporary)):
            for filename, questions in grouped.items():
                document_path = ROOT / "evaluation" / "corpus" / filename
                if not document_path.is_file():
                    raise FileNotFoundError(f"Benchmark document missing: {document_path}")
                loaded = load_document(document_path, source_name=filename)
                chunks = split_documents(loaded)
                if not chunks:
                    raise ValueError(f"No chunks in {filename}")

                # Resolve and validate all labelled evidence BEFORE any indexing.
                gold_ids_by_question = {
                    example["id"]: relevant_chunk_ids(chunks, example["evidence"])
                    for example in questions if example["answerable"]
                }
                document_id = new_document_id()
                vector_store.create_vector_store(chunks, document_id=document_id)

                for example in questions:
                    retrieved = vector_store.retrieve_relevant_chunks(
                        example["question"], document_id=document_id
                    )
                    retrieved_ids = [int(doc.metadata["chunk_id"]) for doc in retrieved]
                    result = {
                        "id": example["id"],
                        "document": filename,
                        "question": example["question"],
                        "answerable": example["answerable"],
                        "retrieved_ids": retrieved_ids,
                        "retrieved_scores": [doc.metadata.get("relevance_score") for doc in retrieved],
                    }
                    if example["answerable"]:
                        gold_ids = gold_ids_by_question[example["id"]]
                        result["gold_chunk_ids"] = sorted(gold_ids)
                        result.update(evaluate_ranking(retrieved_ids, gold_ids, K_VALUES))
                    else:
                        result["abstained"] = not bool(retrieved_ids)
                    rows.append(result)

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "evaluation_dataset": "evaluation/questions.jsonl",
        "configuration": {
            "embedding_model": EMBEDDING_MODEL,
            "retrieval_k": RETRIEVAL_K,
            "min_relevance_score": MIN_RELEVANCE_SCORE,
            "k_values": list(K_VALUES),
            "retrieval_is_thresholded": True,
        },
        "summary": aggregate_results(rows, K_VALUES),
        "per_question": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    examples = load_examples(args.dataset)
    report = run_evaluation(examples)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("\nRetrieval benchmark (labelled, local, thresholded)")
    print(f"Positive questions: {report['summary']['positive_queries']}")
    print(f"Negative questions: {report['summary']['negative_queries']}")
    for metric, value in report["summary"].items():
        if metric not in {"positive_queries", "negative_queries"}:
            print(f"  {metric}: {'N/A' if value is None else f'{value:.4f}'}")
    print(f"Report: {args.output}")
    print("Note: a small authored benchmark, not evidence of production generalization.")


if __name__ == "__main__":
    main()
