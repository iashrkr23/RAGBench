"""Embedding generation wrappers using Sentence Transformers."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ragbench.core.config import EmbeddingConfig
from ragbench.core.logging_config import get_logger

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

logger = get_logger(__name__)


class SentenceTransformerEmbedder:
    """Lazy-loading Sentence Transformer embedder for chunks and queries."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        batch_size: int = 32,
        normalize_embeddings: bool = True,
        model: SentenceTransformer | None = None,
    ) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self.normalize_embeddings = normalize_embeddings
        self._model = model

    @classmethod
    def from_config(cls, config: EmbeddingConfig) -> SentenceTransformerEmbedder:
        """Construct from EmbeddingConfig."""
        return cls(
            model_name=config.model_name,
            batch_size=config.batch_size,
            normalize_embeddings=config.normalize_embeddings,
        )

    def warmup(self) -> None:
        """Pre-load the underlying model so query latency measurements exclude cold load."""
        self._get_model()

    def _get_model(self) -> SentenceTransformer:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            logger.info("Loading embedding model '%s'", self.model_name)
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """Encode a list of texts into a float32 numpy array of shape (N, D)."""
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        model = self._get_model()
        vectors = model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=self.normalize_embeddings,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        """Encode a single query string into a 1D float32 numpy vector."""
        if not query.strip():
            raise ValueError("Query text cannot be empty.")
        matrix = self.embed_texts([query])
        return matrix[0]
