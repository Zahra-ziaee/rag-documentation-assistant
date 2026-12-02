
r"""Run source-grounded answer checks with the local Qwen/Ollama LLM.

Examples:
    .venv\Scripts\python.exe -m scripts.evaluate_answers --ids sql01 sql02 ml01 ml_neg
    .venv\Scripts\python.exe -m scripts.evaluate_answers --all

Evidence and answers are saved locally under results/rag_eval/.
Automatic citation checks do not prove factual faithfulness.
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from dotenv import load_dotenv

from scripts.evaluate_retrieval import (
    ROOT,
    DEFAULT_DATA,
    load_examples,
    relevant_chunk_ids,
)

from src.answer_metrics import (
    assess_answer,
    make_review_template,
    summarize_automatic,
)

from src.llm_answer import (
    INSUFFICIENT_EVIDENCE,
    MAX_CONTEXT_CHARS_PER_SOURCE,
    generate_grounded_answer,
)

DEFAULT_OUTPUT = (
    ROOT / "results" / "rag_eval" / "answer_metrics.json"
)

DEFAULT_REVIEWS = (
    ROOT / "results" / "rag_eval" / "answer_reviews.jsonl"
)


def pick_cases(
    examples: list[dict],
    ids: list[str] | None,
) -> list[dict]:
    if ids is None:
        return examples

    if not ids or len(ids) != len(set(ids)):
        raise ValueError("--ids requires unique question IDs")

    by_id = {row["id"]: row for row in examples}
    unknown = set(ids) - by_id.keys()

    if unknown:
        raise ValueError(
            f"Unknown question IDs: {sorted(unknown)}"
        )

    return [by_id[case_id] for case_id in ids]


def run_answer_evaluation(
    examples: list[dict],
    *,
    generator=generate_grounded_answer,
) -> dict:
    """Evaluate answers using the production retrieval pipeline.

    Use a temporary Chroma database to avoid modifying
    collections belonging to Streamlit users.
    """
    if not examples:
        raise ValueError(
            "Select at least one benchmark question"
        )

    from src.config import (
        EMBEDDING_MODEL,
        MIN_RELEVANCE_SCORE,
        RETRIEVAL_K,
    )

    from src.document_loader import load_document
    from src.document_scope import new_document_id
    from src.text_splitter import split_documents
    from src import vector_store

    grouped: dict[str, list[dict]] = {}

    for example in examples:
        grouped.setdefault(
            example["document"], []
        ).append(example)

    rows = []

    with TemporaryDirectory(
        prefix="rag_answer_eval_",
        ignore_cleanup_errors=True,
    ) as temp:

        with patch.object(
            vector_store,
            "VECTORSTORE_DIR",
            Path(temp),
        ):

            for filename, cases in grouped.items():

                file_path = (
                    ROOT / "evaluation" / "corpus" / filename
                )

                if not file_path.is_file():
                    raise FileNotFoundError(
                        f"Benchmark document missing: {file_path}"
                    )

                chunks = split_documents(
                    load_document(
                        file_path,
                        source_name=filename,
                    )
                )

                if not chunks:
                    raise ValueError(
                        f"Document has no chunks: {filename}"
                    )

                gold = {
                    case["id"]: relevant_chunk_ids(
                        chunks,
                        case["evidence"],
                    )
                    for case in cases
                    if case["answerable"]
                }

                doc_id = new_document_id()

                vector_store.create_vector_store(
                    chunks,
                    document_id=doc_id,
                )

                for case in cases:

                    retrieved = (
                        vector_store.retrieve_relevant_chunks(
                            case["question"],
                            document_id=doc_id,
                        )
                    )

                    chunk_ids = [
                        int(doc.metadata["chunk_id"])
                        for doc in retrieved
                    ]

                    answer = INSUFFICIENT_EVIDENCE
                    failed = False

                    if retrieved:
                        try:
                            answer = generator(
                                case["question"],
                                retrieved,
                            )

                        except Exception as exc:
                            # Print safe diagnostic categories.
                            # Avoid printing raw provider errors,
                            # which may contain sensitive data.

                            print(
                                f"\nGENERATION ERROR - {case['id']}\n"
                                f"Type: {type(exc).__name__}\n"
                                f"Cause type: "
                                f"{type(exc.__cause__).__name__ if exc.__cause__ else 'None'}"
                            )

                            reason = str(exc)

                            if reason == (
                                "The LLM returned an empty answer."
                            ):
                                print(
                                    "DIAGNOSIS: EMPTY_ANSWER"
                                )

                            elif reason.startswith(
                                "The generated answer has missing or invalid source citations."
                            ):
                                print(
                                    "DIAGNOSIS: INVALID_CITATIONS"
                                )

                            else:
                                print(
                                    "DIAGNOSIS: OTHER_RUNTIME_ERROR"
                                )

                            failed = True
                            answer = None

                    checks = assess_answer(
                        answerable=case["answerable"],
                        answer=answer,
                        retrieved_chunk_ids=chunk_ids,
                        gold_chunk_ids=gold.get(case["id"]),
                        generation_error=failed,
                    )

                    rows.append(
                        {
                            "id": case["id"],
                            "document": filename,
                            "question": case["question"],
                            "answerable": case["answerable"],
                            "reference_evidence": case["evidence"],
                            "gold_chunk_ids": sorted(
                                gold.get(case["id"], [])
                            ),
                            "retrieved_sources": [
                                {
                                    "marker": index,
                                    "chunk_id": int(
                                        doc.metadata["chunk_id"]
                                    ),
                                    "source": doc.metadata.get(
                                        "source"
                                    ),
                                    "similarity": doc.metadata.get(
                                        "relevance_score"
                                    ),
                                    "text_sent_to_llm": (
                                        doc.page_content[
                                            :MAX_CONTEXT_CHARS_PER_SOURCE
                                        ]
                                    ),
                                }
                                for index, doc in enumerate(
                                    retrieved, 1
                                )
                            ],
                            "model_called": bool(retrieved),
                            "answer": answer,
                            "checks": checks,
                        }
                    )

    return {
        "generated_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "dataset": "evaluation/questions.jsonl",
        "model": os.getenv(
            "RAG_LLM_MODEL",
            "gpt-4o-mini",
        ),
        "embedding_model": EMBEDDING_MODEL,
        "retrieval_k": RETRIEVAL_K,
        "min_relevance_score": MIN_RELEVANCE_SCORE,
        "summary": summarize_automatic(rows),
        "per_question": rows,
        "interpretation": (
            "Citation-marker validity and gold-chunk alignment "
            "do not prove factual faithfulness, answer accuracy, "
            "or claim-level citation support. "
            "Complete the human review sheet for those metrics."
        ),
    }


def write_review_template(
    path: Path,
    rows: list[dict],
):
    """Create review sheet without overwriting annotations."""

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if path.exists():
        print(
            f"Existing manual review sheet preserved: {path}"
        )
        return

    records = make_review_template(rows)

    with path.open(
        "w",
        encoding="utf-8",
    ) as file:
        for record in records:
            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                ) + "\n"
            )

    print(
        f"Manual review sheet: {path} "
        f"({len(records)} candidate answers)"
    )


def main():

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    selection = parser.add_mutually_exclusive_group(
        required=True
    )

    selection.add_argument(
        "--ids",
        nargs="+",
        help="Question IDs to score first",
    )

    selection.add_argument(
        "--all",
        action="store_true",
        help="Run all 16 questions",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
    )

    parser.add_argument(
        "--reviews",
        type=Path,
        default=DEFAULT_REVIEWS,
    )

    args = parser.parse_args()

    load_dotenv()

    examples = pick_cases(
        load_examples(DEFAULT_DATA),
        None if args.all else args.ids,
    )

    if (
        any(example["answerable"] for example in examples)
        and not os.getenv("OPENAI_API_KEY")
    ):
        parser.error(
            "Set OPENAI_API_KEY in local .env "
            "(use 'ollama' for local Ollama)"
        )

    report = run_answer_evaluation(examples)

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    args.output.write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False,
        ) + "\n",
        encoding="utf-8",
    )

    write_review_template(
        args.reviews,
        report["per_question"],
    )

    print(
        "\nAnswer-quality benchmark "
        "(synthetic corpus; not a faithfulness score)"
    )

    for key, value in report["summary"].items():
        print(f"  {key}: {value}")

    print(
        f"Answer and retrieved evidence report: "
        f"{args.output}"
    )

    print(
        "Review each generated answer against retrieved "
        "evidence before assigning quality metrics."
    )

    if report["summary"]["generation_error_count"]:
        raise SystemExit(
            "Some generations failed; check "
            "model/endpoint/citation behavior and review report."
        )


if __name__ == "__main__":
    main()
