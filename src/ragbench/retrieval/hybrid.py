"""Hybrid retriever combining Dense and BM25 rankings via Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations

from dataclasses import dataclass

from ragbench.core.models import RetrievedChunk
from ragbench.retrieval.bm25 import BM25Retriever
from ragbench.retrieval.dense import DenseRetriever


@dataclass
class _FusionEntry:
    chunk_obj: RetrievedChunk
    rrf_score: float = 0.0
    dense_score: float | None = None
    dense_rank: int | None = None
    bm25_score: float | None = None
    bm25_rank: int | None = None


def reciprocal_rank_fusion(
    dense_results: list[RetrievedChunk],
    bm25_results: list[RetrievedChunk],
    rrf_k: int = 60,
    dense_weight: float = 0.5,
    bm25_weight: float = 0.5,
    top_k: int = 5,
) -> list[RetrievedChunk]:
    """Fuse dense and BM25 ranked lists using weighted Reciprocal Rank Fusion."""
    if rrf_k <= 0:
        raise ValueError("rrf_k must be positive.")
    if dense_weight < 0 or bm25_weight < 0 or (dense_weight == 0 and bm25_weight == 0):
        raise ValueError("Weights must be non-negative with at least one > 0.")

    entries: dict[str, _FusionEntry] = {}

    for item in dense_results:
        cid = item.chunk.chunk_id
        entry = entries.setdefault(cid, _FusionEntry(chunk_obj=item))
        entry.dense_score = item.score
        entry.dense_rank = item.rank
        entry.rrf_score += dense_weight * (1.0 / (rrf_k + item.rank))

    for item in bm25_results:
        cid = item.chunk.chunk_id
        entry = entries.setdefault(cid, _FusionEntry(chunk_obj=item))
        entry.bm25_score = item.score
        entry.bm25_rank = item.rank
        entry.rrf_score += bm25_weight * (1.0 / (rrf_k + item.rank))

    sorted_entries = sorted(
        entries.values(),
        key=lambda e: (-e.rrf_score, e.dense_rank or 10**9, e.bm25_rank or 10**9),
    )

    fused: list[RetrievedChunk] = []
    for rank_idx, entry in enumerate(sorted_entries[:top_k], start=1):
        comp_scores: dict[str, float] = {"rrf": entry.rrf_score}
        if entry.dense_score is not None:
            comp_scores["dense"] = entry.dense_score
        if entry.dense_rank is not None:
            comp_scores["dense_rank"] = float(entry.dense_rank)
        if entry.bm25_score is not None:
            comp_scores["bm25"] = entry.bm25_score
        if entry.bm25_rank is not None:
            comp_scores["bm25_rank"] = float(entry.bm25_rank)

        fused.append(
            RetrievedChunk(
                chunk=entry.chunk_obj.chunk,
                score=entry.rrf_score,
                rank=rank_idx,
                retriever="hybrid_rrf",
                component_scores=comp_scores,
            )
        )
    return fused


class HybridRRFRetriever:
    """Combines DenseRetriever and BM25Retriever using weighted Reciprocal Rank Fusion."""

    def __init__(
        self,
        dense_retriever: DenseRetriever,
        bm25_retriever: BM25Retriever,
        rrf_k: int = 60,
        dense_weight: float = 0.5,
        bm25_weight: float = 0.5,
        candidate_k: int = 20,
    ) -> None:
        self.dense_retriever = dense_retriever
        self.bm25_retriever = bm25_retriever
        self.rrf_k = rrf_k
        self.dense_weight = dense_weight
        self.bm25_weight = bm25_weight
        self.candidate_k = candidate_k

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        candidate_k: int | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve candidate_k from each backend and return fused top_k chunks."""
        effective_candidate_k = max(top_k, candidate_k or self.candidate_k)
        dense_hits = self.dense_retriever.retrieve(query, top_k=effective_candidate_k)
        bm25_hits = self.bm25_retriever.retrieve(query, top_k=effective_candidate_k)
        return reciprocal_rank_fusion(
            dense_results=dense_hits,
            bm25_results=bm25_hits,
            rrf_k=self.rrf_k,
            dense_weight=self.dense_weight,
            bm25_weight=self.bm25_weight,
            top_k=top_k,
        )
