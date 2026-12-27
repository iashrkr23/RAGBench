"""Embedding generation wrappers using Sentence Transformers with device selection and caching."""

from __future__ import annotations

from collections import OrderedDict
from threading import Lock
from typing import TYPE_CHECKING

import numpy as np

from ragbench.core.config import EmbeddingConfig
from ragbench.core.logging_config import get_logger

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

logger = get_logger(__name__)


def resolve_device(preferred: str = "auto") -> str:
    """Resolve execution device ('cpu', 'cuda', or 'mps') safely."""
    pref = preferred.lower().strip()
    if pref != "auto":
        return pref
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


class SentenceTransformerEmbedder:
    """Lazy-loading Sentence Transformer embedder with optional query LRU cache."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        batch_size: int = 32,
        normalize_embeddings: bool = True,
        device: str = "auto",
        enable_query_cache: bool = True,
        cache_max_size: int = 2048,
        model: SentenceTransformer | None = None,
    ) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self.normalize_embeddings = normalize_embeddings
        self.requested_device = device
        self.device = resolve_device(device)
        self.enable_query_cache = enable_query_cache
        self.cache_max_size = max(1, cache_max_size)
        self._model = model
        self._query_cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._cache_lock = Lock()
        self.cache_hits = 0
        self.cache_misses = 0

    @classmethod
    def from_config(cls, config: EmbeddingConfig) -> SentenceTransformerEmbedder:
        """Construct from EmbeddingConfig."""
        return cls(
            model_name=config.model_name,
            batch_size=config.batch_size,
            normalize_embeddings=config.normalize_embeddings,
            device=config.device,
            enable_query_cache=config.enable_query_cache,
        )

    def warmup(self) -> None:
        """Pre-load the underlying model so query latency measurements exclude cold load."""
        self._get_model()

    def reset_cache(self) -> None:
        """Clear cached query embeddings and reset hit/miss counters."""
        with self._cache_lock:
            self._query_cache.clear()
            self.cache_hits = 0
            self.cache_misses = 0

    def cache_stats(self) -> dict[str, float | int]:
        """Return query cache hit/miss telemetry."""
        total = self.cache_hits + self.cache_misses
        return {
            "hits": self.cache_hits,
            "misses": self.cache_misses,
            "size": len(self._query_cache),
            "hit_rate": (self.cache_hits / float(total)) if total > 0 else 0.0,
        }

    def _get_model(self) -> SentenceTransformer:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            logger.info(
                "Loading embedding model '%s' on device='%s'",
                self.model_name,
                self.device,
            )
            self._model = SentenceTransformer(self.model_name, device=self.device)
        return self._model

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """Encode a list of texts into a float32 numpy array of shape (N, D)."""
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        model = self._get_model()
        try:
            import torch

            ctx = torch.inference_mode()
        except Exception:
            from contextlib import nullcontext

            ctx = nullcontext()

        with ctx:
            vectors = model.encode(
                texts,
                batch_size=self.batch_size,
                normalize_embeddings=self.normalize_embeddings,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        return np.asarray(vectors, dtype=np.float32)

    def embed_query(self, query: str, use_cache: bool | None = None) -> np.ndarray:
        """Encode a single query string into a 1D float32 numpy vector."""
        if not query.strip():
            raise ValueError("Query text cannot be empty.")

        cache_active = self.enable_query_cache if use_cache is None else use_cache
        cache_key = query.strip()
        if cache_active:
            with self._cache_lock:
                if cache_key in self._query_cache:
                    self._query_cache.move_to_end(cache_key)
                    self.cache_hits += 1
                    return self._query_cache[cache_key]

        vector = self.embed_texts([query])[0]
        if cache_active:
            with self._cache_lock:
                self.cache_misses += 1
                self._query_cache[cache_key] = vector
                self._query_cache.move_to_end(cache_key)
                if len(self._query_cache) > self.cache_max_size:
                    self._query_cache.popitem(last=False)
        return vector
