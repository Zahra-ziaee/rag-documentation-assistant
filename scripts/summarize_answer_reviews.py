r"""Summarize explicitly HUMAN-labelled RAG answer quality; never invent grades.

After editing results/rag_eval/answer_reviews.jsonl with true/false/null labels:
    .venv\Scripts\python.exe -m scripts.summarize_answer_reviews
"""

import argparse
import json
from pathlib import Path

from scripts.evaluate_answers import DEFAULT_OUTPUT, DEFAULT_REVIEWS
from src.answer_metrics import make_review_template, summarize_manual_reviews


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--reviews", type=Path, default=DEFAULT_REVIEWS)
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    expected = {entry["id"] for entry in make_review_template(report["per_question"])}
    reviews = [json.loads(line) for line in args.reviews.read_text(encoding="utf-8").splitlines() if line.strip()]
    summary = summarize_manual_reviews(reviews, expected)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print("Note: pass rates are ONLY among manually reviewed answers, not the full dataset.")


if __name__ == "__main__":
    main()
