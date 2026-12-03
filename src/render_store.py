"""Bounded session-local exact cosine retrieval using CPU ONNX embeddings.

The only shared resource is the embedding model, never user documents.
"""
from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
from pathlib import PurePosixPath
from threading import Lock
from typing import Callable
import os

import numpy as np

from src.config import EMBEDDING_MODEL, RETRIEVAL_K
from src.document_scope import collection_name_for

MAX_RENDER_UPLOAD_BYTES = 24 * 1024
MAX_RENDER_CHUNKS = 32
RENDER_MIN_RELEVANCE_SCORE = 0.35  # Candidate; validate independently on labelled data.
EMBEDDING_DIM = 384
_MODEL_LOCK = Lock()


@lru_cache(maxsize=1)
def _get_model():
    from fastembed import TextEmbedding
    return TextEmbedding(
        model_name=EMBEDDING_MODEL, threads=1,
        cache_dir=os.getenv("FASTEMBED_CACHE_PATH") or None,
    )


def encode_texts(texts):
    """Use one process-wide model, one inference at a time, and small batches."""
    with _MODEL_LOCK:
        try:
            return list(_get_model().embed(list(texts), batch_size=1))
        except Exception as exc:
            raise RuntimeError("Local ONNX embedding failed.") from exc


def read_render_text(filename: str, contents: bytes) -> tuple[str, str]:
    """Accept bounded UTF-8 TXT/Markdown only, without touching disk."""
    if not isinstance(filename, str) or "\x00" in filename:
        raise ValueError("Invalid filename.")
    name = filename.replace("\\", "/").rsplit("/", 1)[-1]
    if not name or PurePosixPath(name).suffix.lower() not in {".txt", ".md"}:
        raise ValueError("The lightweight demo accepts TXT and Markdown only.")
    if not 0 < len(contents) <= MAX_RENDER_UPLOAD_BYTES:
        raise ValueError("The lightweight demo accepts files up to 24 KiB.")
    try:
        text = contents.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("Upload a UTF-8 text or Markdown file.") from exc
    if not text.strip():
        raise ValueError("The document has no readable text.")
    return name, text


def _normalized_matrix(vectors, count: int) -> np.ndarray:
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.shape != (count, EMBEDDING_DIM) or not np.isfinite(arr).all():
        raise RuntimeError("Embedding model returned invalid vectors.")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    if np.any(norms <= 0) or not np.isfinite(norms).all():
        raise RuntimeError("Embedding model returned zero or invalid vectors.")
    return arr / norms


class RenderIndex:
    """Per-session index: never stored globally, and rejects other document IDs."""

    def __init__(self, chunks, *, document_id: str, embedder: Callable = encode_texts):
        collection_name_for(document_id)
        if not 1 <= len(chunks) <= MAX_RENDER_CHUNKS:
            raise ValueError("The lightweight demo supports at most 32 chunks.")
        self._document_id = document_id
        self._embedder = embedder
        self._chunks = deepcopy(chunks)
        for chunk in self._chunks:
            chunk.metadata["document_id"] = document_id
        self._vectors = _normalized_matrix(
            embedder([chunk.page_content for chunk in self._chunks]), len(self._chunks)
        )

    def retrieve(self, question: str, *, document_id: str) -> list:
        collection_name_for(document_id)
        if document_id != self._document_id:
            raise ValueError("Document index does not belong to the current session.")
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question must not be empty.")
        query = _normalized_matrix(self._embedder([question.strip()]), 1)[0]
        scores = np.clip(self._vectors @ query, -1.0, 1.0)
        # Stable tie-break by original chunk order; threshold before rounding.
        indices = sorted(range(len(scores)), key=lambda i: (-float(scores[i]), i))
        results = []
        for i in indices[:RETRIEVAL_K]:
            if float(scores[i]) < RENDER_MIN_RELEVANCE_SCORE:
                continue
            chunk = deepcopy(self._chunks[i])
            chunk.metadata["relevance_score"] = round(float(scores[i]), 4)
            results.append(chunk)
        return results
