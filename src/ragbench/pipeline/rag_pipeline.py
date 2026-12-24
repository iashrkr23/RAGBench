"""Configurable RAG pipeline orchestrating chunking, indexing, retrieval, reranking, and generation."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass
from typing import Any, Literal

from ragbench.chunking import RecursiveChunker, SemanticChunker
from ragbench.core.config import AppConfig
from ragbench.core.logging_config import get_logger
from ragbench.core.models import Chunk, Document, RAGResponse, RetrievedChunk
from ragbench.embeddings import SentenceTransformerEmbedder
from ragbench.generation import GeminiGenerator
from ragbench.reranking import CrossEncoderReranker
from ragbench.retrieval import BM25Retriever, DenseRetriever, HybridRRFRetriever
from ragbench.vectorstore import ChromaVectorStore

logger = get_logger(__name__)

StrategyName = Literal["baseline", "semantic", "hybrid", "hybrid_rerank"]

STRATEGY_LABELS: dict[str, str] = {
    "baseline": "A. Baseline RAG",
    "semantic": "B. Semantic RAG",
    "hybrid": "C. Hybrid RAG (RRF)",
    "hybrid_rerank": "D. Hybrid + Cross-Encoder Rerank",
}


@dataclass
class PipelineSettings:
    """Explicit, reproducible parameters for a single experimental RAG configuration."""

    strategy: StrategyName = "baseline"
    chunking_mode: Literal["fixed", "semantic"] | None = None
    chunk_size: int = 512
    chunk_overlap: int = 64
    semantic_similarity_threshold: float = 0.75
    semantic_min_chunk_chars: int = 150
    semantic_max_chunk_chars: int = 1200
    top_k: int = 5
    candidate_k: int = 20
    rrf_k: int = 60
    dense_weight: float = 0.5
    bm25_weight: float = 0.5
    rerank_top_k: int = 5

    def __post_init__(self) -> None:
        if self.strategy not in STRATEGY_LABELS:
            raise ValueError(
                f"Unknown strategy '{self.strategy}'. Choose from {sorted(STRATEGY_LABELS)}."
            )
        if self.chunking_mode is None:
            self.chunking_mode = "semantic" if self.strategy == "semantic" else "fixed"
        if self.top_k <= 0 or self.candidate_k < self.top_k:
            raise ValueError("Require 0 < top_k <= candidate_k.")
        if self.rerank_top_k <= 0:
            raise ValueError("rerank_top_k must be positive.")

    @classmethod
    def from_app_config(
        cls,
        strategy: StrategyName,
        config: AppConfig,
        **overrides: Any,
    ) -> PipelineSettings:
        """Build PipelineSettings from AppConfig with optional overrides."""
        params: dict[str, Any] = {
            "strategy": strategy,
            "chunk_size": config.chunking.chunk_size,
            "chunk_overlap": config.chunking.chunk_overlap,
            "semantic_similarity_threshold": config.chunking.semantic_similarity_threshold,
            "semantic_min_chunk_chars": config.chunking.semantic_min_chunk_chars,
            "semantic_max_chunk_chars": config.chunking.semantic_max_chunk_chars,
            "top_k": config.retrieval.top_k,
            "candidate_k": config.retrieval.candidate_k,
            "rrf_k": config.retrieval.rrf_k,
            "dense_weight": config.retrieval.dense_weight,
            "bm25_weight": config.retrieval.bm25_weight,
            "rerank_top_k": config.reranking.top_k,
        }
        params.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**params)

    def fingerprint(self) -> str:
        """Short deterministic hash of settings for collection isolation and tracking."""
        payload = json.dumps(asdict(self), sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:10]


@dataclass
class IndexStats:
    """Summary telemetry from indexing a corpus into a pipeline."""

    strategy: str
    chunking_mode: str
    document_count: int
    chunk_count: int
    indexing_latency_ms: float


class RAGPipeline:
    """End-to-end configurable RAG pipeline supporting strategies A, B, C, and D."""

    def __init__(
        self,
        settings: PipelineSettings,
        app_config: AppConfig | None = None,
        embedder: Any | None = None,
        reranker: Any | None = None,
        generator: GeminiGenerator | None = None,
        vector_store: ChromaVectorStore | None = None,
        in_memory_store: bool = False,
    ) -> None:
        self.settings = settings
        self.app_config = app_config or AppConfig()
        self.embedder = embedder or SentenceTransformerEmbedder.from_config(
            self.app_config.embedding
        )
        self.reranker = reranker or (
            CrossEncoderReranker.from_config(self.app_config.reranking)
            if settings.strategy == "hybrid_rerank"
            else None
        )
        self.generator = generator or GeminiGenerator.from_config(
            self.app_config.generation
        )

        if vector_store is not None:
            self.vector_store = vector_store
        else:
            suffix = f"{settings.strategy}_{settings.fingerprint()}"
            self.vector_store = ChromaVectorStore.from_config(
                self.app_config.vectorstore,
                collection_suffix=suffix,
                in_memory=in_memory_store,
            )

        self.dense_retriever = DenseRetriever(
            embedder=self.embedder,
            vector_store=self.vector_store,
        )
        self.bm25_retriever = BM25Retriever()
        self.hybrid_retriever = HybridRRFRetriever(
            dense_retriever=self.dense_retriever,
            bm25_retriever=self.bm25_retriever,
            rrf_k=settings.rrf_k,
            dense_weight=settings.dense_weight,
            bm25_weight=settings.bm25_weight,
            candidate_k=settings.candidate_k,
        )
        self._chunks: list[Chunk] = []

    @property
    def chunks(self) -> list[Chunk]:
        """Return currently indexed chunks."""
        return list(self._chunks)

    def _build_chunker(self):
        if self.settings.chunking_mode == "semantic":
            return SemanticChunker(
                embedder=self.embedder,
                similarity_threshold=self.settings.semantic_similarity_threshold,
                min_chunk_chars=self.settings.semantic_min_chunk_chars,
                max_chunk_chars=self.settings.semantic_max_chunk_chars,
            )
        return RecursiveChunker(
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
        )

    def index_documents(
        self,
        documents: list[Document],
        reset: bool = True,
    ) -> IndexStats:
        """Chunk, embed, and index documents into vector and BM25 stores."""
        t0 = time.perf_counter()
        if reset:
            self.vector_store.reset()
            self._chunks = []

        chunker = self._build_chunker()
        chunks = chunker.chunk_documents(documents)
        if not chunks:
            raise ValueError("No chunks produced from input documents.")

        embeddings = self.embedder.embed_texts([c.text for c in chunks])
        self.vector_store.add_chunks(chunks, embeddings)

        # Build BM25 index whenever hybrid retrieval may be inspected or used
        self._chunks = chunks
        self.bm25_retriever.index(chunks)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        logger.info(
            "Pipeline '%s' indexed %d docs into %d chunks in %.1f ms",
            self.settings.strategy,
            len(documents),
            len(chunks),
            elapsed_ms,
        )
        return IndexStats(
            strategy=self.settings.strategy,
            chunking_mode=self.settings.chunking_mode or "fixed",
            document_count=len(documents),
            chunk_count=len(chunks),
            indexing_latency_ms=elapsed_ms,
        )

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
    ) -> tuple[list[RetrievedChunk], float, float]:
        """Run retrieval (and reranking for Config D) returning (chunks, retrieval_ms, rerank_ms)."""
        if not self._chunks and self.vector_store.count() == 0:
            raise RuntimeError("Pipeline has no indexed documents. Call index_documents() first.")

        effective_top_k = top_k or (
            self.settings.rerank_top_k
            if self.settings.strategy == "hybrid_rerank"
            else self.settings.top_k
        )

        t_ret = time.perf_counter()
        if self.settings.strategy in {"baseline", "semantic"}:
            results = self.dense_retriever.retrieve(query, top_k=effective_top_k)
            retrieval_ms = (time.perf_counter() - t_ret) * 1000.0
            return results, retrieval_ms, 0.0

        if self.settings.strategy == "hybrid":
            results = self.hybrid_retriever.retrieve(
                query,
                top_k=effective_top_k,
                candidate_k=max(effective_top_k, self.settings.candidate_k),
            )
            retrieval_ms = (time.perf_counter() - t_ret) * 1000.0
            return results, retrieval_ms, 0.0

        # Strategy D: Hybrid candidate set -> Cross-Encoder reranking
        candidate_k = max(effective_top_k, self.settings.candidate_k)
        candidates = self.hybrid_retriever.retrieve(
            query,
            top_k=candidate_k,
            candidate_k=candidate_k,
        )
        retrieval_ms = (time.perf_counter() - t_ret) * 1000.0

        if self.reranker is None:
            self.reranker = CrossEncoderReranker.from_config(self.app_config.reranking)

        t_rerank = time.perf_counter()
        reranked = self.reranker.rerank(query, candidates, top_k=effective_top_k)
        rerank_ms = (time.perf_counter() - t_rerank) * 1000.0
        return reranked, retrieval_ms, rerank_ms

    def query(
        self,
        query_text: str,
        top_k: int | None = None,
        generate: bool = True,
        allow_offline_fallback: bool = True,
    ) -> RAGResponse:
        """Execute full retrieval (+ reranking) + generation pipeline."""
        t_total = time.perf_counter()
        retrieved, retrieval_ms, rerank_ms = self.retrieve(query_text, top_k=top_k)

        if generate:
            gen = self.generator.generate(
                query_text,
                retrieved,
                allow_offline_fallback=allow_offline_fallback,
            )
            answer = gen.answer
            citations = gen.citations
            gen_ms = gen.latency_ms
            prompt_tokens = gen.prompt_tokens
            completion_tokens = gen.completion_tokens
            total_tokens = gen.total_tokens
            cost_usd = gen.estimated_cost_usd
            model_name = gen.model_name
            gen_mode = gen.generation_mode
        else:
            from ragbench.generation import build_citations

            answer = ""
            citations = build_citations(retrieved)
            gen_ms = 0.0
            prompt_tokens = 0
            completion_tokens = 0
            total_tokens = 0
            cost_usd = 0.0
            model_name = "retrieval-only"
            gen_mode = "retrieval_only"

        total_ms = (time.perf_counter() - t_total) * 1000.0
        return RAGResponse(
            query=query_text,
            config_name=self.settings.strategy,
            answer=answer,
            citations=citations,
            retrieved_chunks=retrieved,
            retrieval_latency_ms=retrieval_ms,
            rerank_latency_ms=rerank_ms,
            generation_latency_ms=gen_ms,
            total_latency_ms=total_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            estimated_cost_usd=cost_usd,
            model_name=model_name,
            metadata={
                "strategy_label": STRATEGY_LABELS[self.settings.strategy],
                "chunking_mode": self.settings.chunking_mode,
                "generation_mode": gen_mode,
                "settings_fingerprint": self.settings.fingerprint(),
            },
        )
