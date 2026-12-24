"""
vector_store.py
----------------
Wraps Sentence Transformers (for embeddings) and FAISS (for fast
similarity search) behind a small, easy-to-use class.

The class stores each chunk's raw text and metadata alongside its
vector, so a similarity search can return not just "chunk #42" but the
actual text, source document, and page number.
"""

from __future__ import annotations

import os
import pickle
from typing import List, Tuple

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

from document_loader import DocChunk

DEFAULT_MODEL_NAME = "all-MiniLM-L6-v2"


class VectorStore:
    def __init__(self, model_name: str = DEFAULT_MODEL_NAME):
        self.model_name = model_name
        self._model: SentenceTransformer | None = None
        self.index: faiss.Index | None = None
        self.chunks: List[DocChunk] = []

    # ------------------------------------------------------------------
    # Embedding model is loaded lazily so the app starts up quickly and
    # only pays the (one-time) model download / load cost when needed.
    # ------------------------------------------------------------------
    @property
    def model(self) -> SentenceTransformer:
        if self._model is None:
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def _embed(self, texts: List[str]) -> np.ndarray:
        embeddings = self.model.encode(
            texts,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,  # normalized -> inner product == cosine similarity
        )
        return embeddings.astype("float32")

    # ------------------------------------------------------------------
    # Building / updating the index
    # ------------------------------------------------------------------
    def build(self, chunks: List[DocChunk]) -> None:
        """Builds a fresh FAISS index from a list of chunks."""
        if not chunks:
            raise ValueError("Cannot build an index from zero chunks.")

        vectors = self._embed([c.text for c in chunks])
        dim = vectors.shape[1]

        index = faiss.IndexFlatIP(dim)  # inner product on normalized vecs = cosine sim
        index.add(vectors)

        self.index = index
        self.chunks = chunks

    def add(self, chunks: List[DocChunk]) -> None:
        """Adds more chunks to an existing index (or builds one if empty)."""
        if self.index is None:
            self.build(chunks)
            return

        vectors = self._embed([c.text for c in chunks])
        self.index.add(vectors)
        self.chunks.extend(chunks)

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------
    def search(self, query: str, top_k: int = 4) -> List[Tuple[DocChunk, float]]:
        """Returns the top_k most similar chunks to the query, each
        paired with its similarity score (higher is more similar)."""
        if self.index is None or not self.chunks:
            return []

        query_vec = self._embed([query])
        top_k = min(top_k, len(self.chunks))
        scores, indices = self.index.search(query_vec, top_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            results.append((self.chunks[idx], float(score)))
        return results

    # ------------------------------------------------------------------
    # Persistence - lets the app reuse an index across sessions instead
    # of re-embedding every document each time it starts.
    # ------------------------------------------------------------------
    def save(self, folder: str) -> None:
        os.makedirs(folder, exist_ok=True)
        if self.index is not None:
            faiss.write_index(self.index, os.path.join(folder, "index.faiss"))
        with open(os.path.join(folder, "chunks.pkl"), "wb") as f:
            pickle.dump(self.chunks, f)

    def load(self, folder: str) -> bool:
        index_path = os.path.join(folder, "index.faiss")
        chunks_path = os.path.join(folder, "chunks.pkl")
        if not (os.path.exists(index_path) and os.path.exists(chunks_path)):
            return False

        self.index = faiss.read_index(index_path)
        with open(chunks_path, "rb") as f:
            self.chunks = pickle.load(f)
        return True

    def is_ready(self) -> bool:
        return self.index is not None and len(self.chunks) > 0

    def document_names(self) -> List[str]:
        return sorted({c.source for c in self.chunks})
