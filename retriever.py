"""
retriever.py
------------
FAISS-backed vector retriever.

Responsibilities:
  1. Ingest a corpus of text chunks (from a file or a list of strings).
  2. Embed each chunk using embedder.py.
  3. Build a FAISS index for approximate nearest-neighbour search.
  4. Retrieve the top-k most relevant chunks for a given query.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from embedder import embed, embed_single


@dataclass
class RetrievedChunk:
    """A single retrieved document chunk with its relevance score."""
    text: str
    score: float  # cosine similarity in [0, 1]; higher is more relevant
    index: int    # position in the original corpus


class Retriever:
    """
    In-memory FAISS retriever.

    Usage
    -----
    >>> r = Retriever()
    >>> r.load_file("data/docs.txt")   # one chunk per paragraph
    >>> chunks = r.retrieve("What is RAG?", top_k=3)
    """

    def __init__(self) -> None:
        self._chunks: List[str] = []
        self._index = None  # faiss.IndexFlatIP

    # ------------------------------------------------------------------ #
    #  Ingestion                                                           #
    # ------------------------------------------------------------------ #

    def load_texts(self, texts: List[str]) -> None:
        """
        Index a list of text strings (each treated as one chunk).

        Args:
            texts: List of non-empty strings.
        """
        if not texts:
            return

        try:
            import faiss
        except ImportError as exc:
            raise ImportError(
                "faiss-cpu is required. Run: pip install faiss-cpu"
            ) from exc

        self._chunks = [t.strip() for t in texts if t.strip()]
        embeddings = embed(self._chunks)

        # Normalise to unit length so inner-product == cosine similarity
        faiss.normalize_L2(embeddings)

        dim = embeddings.shape[1]
        self._index = faiss.IndexFlatIP(dim)
        self._index.add(embeddings)

    def load_file(self, path: str, separator: str = "\n\n") -> None:
        """
        Load and index a plain-text file.

        The file is split on `separator` (default: blank line) to create
        individual chunks.  Each chunk is treated as one document.

        Args:
            path:      Path to the .txt knowledge-base file.
            separator: String used to split the file into chunks.
        """
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Knowledge base file not found: {path}")

        with open(path, "r", encoding="utf-8") as fh:
            raw = fh.read()

        chunks = [c.strip() for c in raw.split(separator) if c.strip()]
        self.load_texts(chunks)

    # ------------------------------------------------------------------ #
    #  Retrieval                                                           #
    # ------------------------------------------------------------------ #

    def retrieve(
        self,
        query: str,
        top_k: int = 3,
        score_threshold: float = 0.0,
    ) -> List[RetrievedChunk]:
        """
        Return the top-k most relevant chunks for *query*.

        Args:
            query:           Natural-language question or search string.
            top_k:           Maximum number of chunks to return.
            score_threshold: Minimum cosine similarity to include a chunk.

        Returns:
            List of RetrievedChunk objects ordered by descending relevance.
        """
        if self._index is None or not self._chunks:
            return []

        import faiss

        query_vec = embed_single(query).reshape(1, -1)
        faiss.normalize_L2(query_vec)

        k = min(top_k, len(self._chunks))
        scores, indices = self._index.search(query_vec, k)

        results: List[RetrievedChunk] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            if float(score) < score_threshold:
                continue
            results.append(
                RetrievedChunk(
                    text=self._chunks[idx],
                    score=float(score),
                    index=int(idx),
                )
            )

        return results

    # ------------------------------------------------------------------ #
    #  Helpers                                                             #
    # ------------------------------------------------------------------ #

    @property
    def corpus_size(self) -> int:
        """Number of indexed chunks."""
        return len(self._chunks)


def build_context(chunks: List[RetrievedChunk], max_chars: int = 3000) -> str:
    """
    Concatenate retrieved chunks into a single context string for the LLM.

    Chunks are included in descending relevance order and truncated when
    the total character budget is exceeded.

    Args:
        chunks:    Ordered list of RetrievedChunk objects.
        max_chars: Soft character limit for the assembled context block.

    Returns:
        A newline-separated string of chunk texts.
    """
    parts: List[str] = []
    total = 0
    for i, chunk in enumerate(chunks):
        entry = f"[Source {i + 1}]\n{chunk.text}"
        if total + len(entry) > max_chars:
            break
        parts.append(entry)
        total += len(entry)
    return "\n\n".join(parts)
