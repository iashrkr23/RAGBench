"""Cross-Encoder reranker for two-stage high-precision retrieval."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

from ragbench.core.config import RerankingConfig
from ragbench.core.logging_config import get_logger
from ragbench.core.models import RetrievedChunk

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
        model: PairScorer | None = None,
    ) -> None:
        self.model_name = model_name
        self._model = model

    @classmethod
    def from_config(cls, config: RerankingConfig) -> CrossEncoderReranker:
        """Construct from RerankingConfig."""
        return cls(model_name=config.model_name)

    def warmup(self) -> None:
        """Pre-load the underlying Cross-Encoder so rerank latency excludes cold load."""
        self._get_model()

    def _get_model(self) -> PairScorer | CrossEncoder:
        if self._model is None:
            from sentence_transformers import CrossEncoder

            logger.info("Loading Cross-Encoder reranker '%s'", self.model_name)
            self._model = CrossEncoder(self.model_name)
        return self._model

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        """Score (query, chunk.text) pairs and return the top_k reranked chunks."""
        if not query.strip():
            raise ValueError("Query cannot be empty.")
        if top_k <= 0:
            raise ValueError("top_k must be positive.")
        if not candidates:
            return []

        model = self._get_model()
        pairs = [(query, item.chunk.text) for item in candidates]
        raw_scores = model.predict(pairs)
        scores = [float(s) for s in raw_scores]

        scored_items = sorted(
            zip(candidates, scores),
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
