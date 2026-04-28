"""
embedder.py
-----------
Thin wrapper around sentence-transformers that converts text into dense
vector embeddings used by the FAISS retriever.
"""

from __future__ import annotations

from typing import List

import numpy as np

_model = None  # lazy-loaded singleton


def _get_model():
    """Lazily load the embedding model once."""
    global _model
    if _model is None:
        try:
            from sentence_transformers import SentenceTransformer
            _model = SentenceTransformer("all-MiniLM-L6-v2")
        except ImportError as exc:
            raise ImportError(
                "sentence-transformers is required. "
                "Run: pip install sentence-transformers"
            ) from exc
    return _model


def embed(texts: List[str]) -> np.ndarray:
    """
    Embed a list of strings into a 2-D float32 numpy array of shape
    (len(texts), embedding_dim).

    Args:
        texts: List of strings to embed.

    Returns:
        numpy array of shape (N, D) with float32 values.
    """
    if not texts:
        return np.empty((0, 384), dtype=np.float32)

    model = _get_model()
    embeddings = model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
    return embeddings.astype(np.float32)


def embed_single(text: str) -> np.ndarray:
    """
    Embed a single string and return a 1-D float32 numpy array.

    Args:
        text: String to embed.

    Returns:
        numpy array of shape (D,) with float32 values.
    """
    return embed([text])[0]
