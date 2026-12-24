"""Dense vector retrieval using an embedder and ChromaVectorStore."""

from __future__ import annotations

from typing import Protocol

import numpy as np

from ragbench.core.models import RetrievedChunk
from ragbench.vectorstore.chroma_store import ChromaVectorStore


class QueryEmbedder(Protocol):
    """Protocol for embedding a query string into a 1D vector."""

    def embed_query(self, query: str) -> np.ndarray:
        """Encode query text."""


class DenseRetriever:
    """Top-K dense similarity retriever backed by ChromaDB."""

    def __init__(self, embedder: QueryEmbedder, vector_store: ChromaVectorStore) -> None:
        self.embedder = embedder
        self.vector_store = vector_store

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        """Retrieve the top_k most similar chunks for query."""
        if not query.strip():
            raise ValueError("Query cannot be empty.")
        if top_k <= 0:
            raise ValueError("top_k must be positive.")
        query_embedding = self.embedder.embed_query(query)
        return self.vector_store.query(query_embedding=query_embedding, top_k=top_k)
