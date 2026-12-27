"""Cross-Encoder reranker with batch inference, device resolution, and score caching."""

from __future__ import annotations

import hashlib
import inspect
from collections import OrderedDict
from contextlib import nullcontext
from threading import Lock
from typing import TYPE_CHECKING, Protocol

from ragbench.core.config import RerankingConfig
from ragbench.core.logging_config import get_logger
from ragbench.core.models import RetrievedChunk
from ragbench.embeddings.embedder import resolve_device

if TYPE_CHECKING:
    from sentence_transformers import CrossEncoder

logger = get_logger(__name__)


class PairScorer(Protocol):
    """Protocol matching sentence_transformers.CrossEncoder.predict."""

    def predict(self, sentences: list[tuple[str, str]]) -> list[float]:
        """Score (query, document) pairs."""


class CrossEncoderReranker:
    """Reranks candidate chunks using a Cross-Encoder relevance model."""

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        batch_size: int = 32,
        device: str = "auto",
        enable_cache: bool = True,
        cache_max_size: int = 4096,
        model: PairScorer | None = None,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")
        self.model_name = model_name
        self.batch_size = batch_size
        self.requested_device = device
        self.device = resolve_device(device)
        self.enable_cache = enable_cache
        self.cache_max_size = max(1, cache_max_size)
        self._model = model
        self._score_cache: OrderedDict[tuple[str, str], float] = OrderedDict()
        self._cache_lock = Lock()
        self.cache_hits = 0
        self.cache_misses = 0

    @classmethod
    def from_config(cls, config: RerankingConfig) -> CrossEncoderReranker:
        """Construct from RerankingConfig."""
        return cls(
            model_name=config.model_name,
            batch_size=config.batch_size,
            device=config.device,
            enable_cache=config.enable_cache,
        )

    def warmup(self) -> None:
        """Pre-load the underlying Cross-Encoder so rerank latency excludes cold load."""
        self._get_model()

    def reset_cache(self) -> None:
        """Clear cached pair scores and reset hit/miss counters."""
        with self._cache_lock:
            self._score_cache.clear()
            self.cache_hits = 0
            self.cache_misses = 0

    def cache_stats(self) -> dict[str, float | int]:
        """Return pair-score cache hit/miss telemetry."""
        total = self.cache_hits + self.cache_misses
        return {
            "hits": self.cache_hits,
            "misses": self.cache_misses,
            "size": len(self._score_cache),
            "hit_rate": (self.cache_hits / float(total)) if total > 0 else 0.0,
        }

    def _get_model(self) -> PairScorer | CrossEncoder:
        if self._model is None:
            from sentence_transformers import CrossEncoder

            logger.info(
                "Loading Cross-Encoder reranker '%s' on device='%s' (batch_size=%d)",
                self.model_name,
                self.device,
                self.batch_size,
            )
            self._model = CrossEncoder(self.model_name, device=self.device)
        return self._model

    def _predict_batch(self, pairs: list[tuple[str, str]], batch_size: int) -> list[float]:
        model = self._get_model()
        try:
            import torch

            ctx = torch.inference_mode()
        except Exception:
            ctx = nullcontext()

        with ctx:
            try:
                sig = inspect.signature(model.predict)
                if "batch_size" in sig.parameters:
                    kwargs: dict = {"batch_size": batch_size}
                    if "show_progress_bar" in sig.parameters:
                        kwargs["show_progress_bar"] = False
                    raw_scores = model.predict(pairs, **kwargs)
                else:
                    raw_scores = model.predict(pairs)
            except (TypeError, ValueError):
                raw_scores = model.predict(pairs)
        return [float(s) for s in raw_scores]

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_k: int = 5,
        batch_size: int | None = None,
        use_cache: bool | None = None,
    ) -> list[RetrievedChunk]:
        """Score (query, chunk.text) pairs and return the top_k reranked chunks."""
        if not query.strip():
            raise ValueError("Query cannot be empty.")
        if top_k <= 0:
            raise ValueError("top_k must be positive.")
        if not candidates:
            return []

        effective_batch = batch_size or self.batch_size
        cache_active = self.enable_cache if use_cache is None else use_cache
        q_norm = query.strip()

        scores: list[float | None] = [None] * len(candidates)
        missing_indices: list[int] = []
        missing_pairs: list[tuple[str, str]] = []
        missing_keys: list[tuple[str, str]] = []

        for idx, item in enumerate(candidates):
            text_digest = hashlib.sha1(item.chunk.text.encode("utf-8")).hexdigest()[:16]
            key = (q_norm, text_digest)
            if cache_active:
                with self._cache_lock:
                    if key in self._score_cache:
                        self._score_cache.move_to_end(key)
                        scores[idx] = self._score_cache[key]
                        self.cache_hits += 1
                        continue
            missing_indices.append(idx)
            missing_pairs.append((query, item.chunk.text))
            missing_keys.append(key)

        if missing_pairs:
            predicted = self._predict_batch(missing_pairs, batch_size=effective_batch)
            for idx, key, score in zip(missing_indices, missing_keys, predicted):
                scores[idx] = score
                if cache_active:
                    with self._cache_lock:
                        self.cache_misses += 1
                        self._score_cache[key] = score
                        self._score_cache.move_to_end(key)
                        if len(self._score_cache) > self.cache_max_size:
                            self._score_cache.popitem(last=False)

        final_scores = [float(s) if s is not None else 0.0 for s in scores]
        scored_items = sorted(
            zip(candidates, final_scores),
            key=lambda pair: (-pair[1], pair[0].rank),
        )

        reranked: list[RetrievedChunk] = []
        for rank_idx, (candidate, rerank_score) in enumerate(
            scored_items[:top_k], start=1
        ):
            merged_scores = dict(candidate.component_scores)
            merged_scores["pre_rerank_score"] = candidate.score
            merged_scores["pre_rerank_rank"] = float(candidate.rank)
            merged_scores["rerank"] = rerank_score
            reranked.append(
                RetrievedChunk(
                    chunk=candidate.chunk,
                    score=rerank_score,
                    rank=rank_idx,
                    retriever="cross_encoder",
                    component_scores=merged_scores,
                )
            )
        return reranked
