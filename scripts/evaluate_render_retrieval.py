"""Evaluate the ONNX render backend on the existing labelled corpus (no LLM API)."""
import json

from scripts.evaluate_retrieval import DEFAULT_DATA, ROOT, K_VALUES, load_examples, relevant_chunk_ids
from src.config import EMBEDDING_MODEL, RETRIEVAL_K
from src.document_scope import new_document_id
from src.render_store import RenderIndex, RENDER_MIN_RELEVANCE_SCORE, read_render_text
from src.retrieval_metrics import aggregate_results, evaluate_ranking


def main():
    from langchain_core.documents import Document
    from src.text_splitter import split_documents

    examples = load_examples(DEFAULT_DATA)
    rows = []
    for filename in sorted({example["document"] for example in examples}):
        path = ROOT / "evaluation" / "corpus" / filename
        name, text = read_render_text(filename, path.read_bytes())
        chunks = split_documents([Document(page_content=text, metadata={"source": name})])
        document_id = new_document_id()
        index = RenderIndex(chunks, document_id=document_id)
        for example in (e for e in examples if e["document"] == filename):
            docs = index.retrieve(example["question"], document_id=document_id)
            retrieved_ids = [int(d.metadata["chunk_id"]) for d in docs]
            row = {"id": example["id"], "document": filename, "answerable": example["answerable"],
                   "retrieved_ids": retrieved_ids,
                   "retrieved_scores": [d.metadata["relevance_score"] for d in docs]}
            if example["answerable"]:
                gold = relevant_chunk_ids(chunks, example["evidence"])
                row["gold_chunk_ids"] = sorted(gold)
                row.update(evaluate_ranking(retrieved_ids, gold, K_VALUES))
            else:
                row["abstained"] = not retrieved_ids
            rows.append(row)
    report = {
        "backend": "fastembed_onnx_session_exact_cosine", "embedding_model": EMBEDDING_MODEL,
        "retrieval_k": RETRIEVAL_K, "min_relevance_score": RENDER_MIN_RELEVANCE_SCORE,
        "summary": aggregate_results(rows, K_VALUES), "per_question": rows,
    }
    output = ROOT / "results" / "rag_eval" / "render_retrieval_metrics.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))
    print("Report:", output)
    print("Provisional fixed threshold; small authored corpus, not a held-out production benchmark.")


if __name__ == "__main__":
    main()
