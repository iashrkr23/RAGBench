"""Configurable RAG pipeline orchestrating chunking, indexing, retrieval, reranking, and generation."""

from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import asdict, dataclass
from typing import Any, Literal

from ragbench.chunking import RecursiveChunker, SemanticChunker
from ragbench.core.config import AppConfig
from ragbench.core.logging_config import get_logger
from ragbench.core.models import Chunk, Document, RAGResponse, RetrievedChunk
from ragbench.embeddings import SentenceTransformerEmbedder
from ragbench.generation import GeminiGenerator
from ragbench.pipeline.router import AdaptiveQueryRouter, RoutingDecision
from ragbench.reranking import CrossEncoderReranker
from ragbench.retrieval import (
    BM25Retriever,
    ContextualChunkEnricher,
    DenseRetriever,
    HyDERetriever,
    HybridRRFRetriever,
    MultiQueryRetriever,
    reciprocal_rank_fusion,
)
from ragbench.vectorstore import ChromaVectorStore

logger = get_logger(__name__)

StrategyName = Literal[
    "baseline",
    "semantic",
    "hybrid",
    "hybrid_rerank",
    "adaptive_router",
]

STRATEGY_LABELS: dict[str, str] = {
    "baseline": "A. Baseline RAG",
    "semantic": "B. Semantic RAG",
    "hybrid": "C. Hybrid RAG (RRF)",
    "hybrid_rerank": "D. Hybrid + Cross-Encoder Rerank",
    "adaptive_router": "E. Adaptive Retrieval Router",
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
    rerank_batch_size: int = 32
    use_hyde: bool = False
    use_multi_query: bool = False
    use_contextual_chunks: bool = False
    use_llm_query_expansion: bool = False
    multi_query_count: int = 3
    hyde_blend_weight: float = 0.35
    router_latency_sensitive: bool = False
    enable_query_cache: bool = True
    enable_confidence_gating: bool = False
    min_dense_score: float = 0.25
    min_rerank_score: float = -2.0
    min_hybrid_rrf_score: float = 0.012
    min_query_term_overlap: float = 0.15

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
        if self.rerank_batch_size <= 0:
            raise ValueError("rerank_batch_size must be positive.")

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
            "rerank_batch_size": config.reranking.batch_size,
            "enable_query_cache": config.reranking.enable_cache,
            "enable_confidence_gating": config.abstention.enable_confidence_gating,
            "min_dense_score": config.abstention.min_dense_score,
            "min_rerank_score": config.abstention.min_rerank_score,
            "min_hybrid_rrf_score": config.abstention.min_hybrid_rrf_score,
            "min_query_term_overlap": config.abstention.min_query_term_overlap,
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


_CONFIDENCE_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "can", "did", "do", "does",
        "for", "from", "how", "in", "is", "it", "many", "much", "of", "on", "or",
        "per", "the", "this", "to", "was", "were", "what", "when", "where", "which",
        "who", "why", "with", "would",
    }
)


def assess_retrieval_confidence(
    query: str,
    retrieved: list[RetrievedChunk],
    settings: PipelineSettings,
) -> tuple[bool, float, str]:
    """Assess whether retrieved evidence clears score and lexical-overlap thresholds."""
    if not retrieved:
        return False, 0.0, "no_chunks_retrieved"

    top = retrieved[0]
    q_tokens = {
        t
        for t in re.findall(r"[a-z0-9]+", query.lower())
        if len(t) >= 2 and t not in _CONFIDENCE_STOPWORDS
    }
    combined_text = " ".join(rc.chunk.text.lower() for rc in retrieved[:3])
    c_tokens = set(re.findall(r"[a-z0-9]+", combined_text))
    term_overlap = (len(q_tokens & c_tokens) / float(len(q_tokens))) if q_tokens else 1.0

    # Primary score check matched to retriever type
    if top.retriever == "cross_encoder":
        score_ok = top.score >= settings.min_rerank_score
        # Sigmoid-normalize logit for a bounded [0, 1] confidence proxy
        norm_score = 1.0 / (1.0 + pow(2.718281828, -max(-10.0, min(10.0, top.score))))
        score_reason = f"rerank_score={top.score:.3f} < min={settings.min_rerank_score:.3f}"
    elif "hybrid" in top.retriever or "multi_query" in top.retriever:
        score_ok = top.score >= settings.min_hybrid_rrf_score
        norm_score = min(1.0, top.score / max(1e-6, settings.min_hybrid_rrf_score * 2.0))
        score_reason = f"rrf_score={top.score:.4f} < min={settings.min_hybrid_rrf_score:.4f}"
    else:
        score_ok = top.score >= settings.min_dense_score
        norm_score = max(0.0, min(1.0, top.score))
        score_reason = f"dense_score={top.score:.3f} < min={settings.min_dense_score:.3f}"

    overlap_ok = term_overlap >= settings.min_query_term_overlap
    confidence = round(0.65 * norm_score + 0.35 * term_overlap, 4)

    reasons: list[str] = []
    if not score_ok:
        reasons.append(score_reason)
    if not overlap_ok:
        reasons.append(
            f"term_overlap={term_overlap:.2f} < min={settings.min_query_term_overlap:.2f}"
        )

    if reasons:
        return False, confidence, "; ".join(reasons)
    return True, confidence, "evidence_sufficient"


class RAGPipeline:
    """End-to-end configurable RAG pipeline supporting strategies A-D, advanced modules, and router."""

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
        needs_reranker = settings.strategy in {"hybrid_rerank", "adaptive_router"}
        self.reranker = reranker or (
            CrossEncoderReranker(
                model_name=self.app_config.reranking.model_name,
                batch_size=settings.rerank_batch_size,
                device=self.app_config.reranking.device,
                enable_cache=settings.enable_query_cache,
            )
            if needs_reranker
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
        self.hyde_retriever = HyDERetriever(
            embedder=self.embedder,
            vector_store=self.vector_store,
            generator=self.generator,
            blend_query_weight=settings.hyde_blend_weight,
            use_llm=settings.use_llm_query_expansion,
        )
        self.contextual_enricher = ContextualChunkEnricher()
        self.router = AdaptiveQueryRouter(
            default_candidate_k=settings.candidate_k,
            enable_hyde_on_conceptual=settings.use_hyde,
            latency_sensitive=settings.router_latency_sensitive,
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
        """Chunk, optionally contextualize, embed, and index documents into vector and BM25 stores."""
        t0 = time.perf_counter()
        if reset:
            self.vector_store.reset()
            self._chunks = []

        chunker = self._build_chunker()
        chunks = chunker.chunk_documents(documents)
        if not chunks:
            raise ValueError("No chunks produced from input documents.")

        if self.settings.use_contextual_chunks:
            chunks = self.contextual_enricher.enrich_chunks(chunks, documents=documents)

        embeddings = self.embedder.embed_texts([c.text for c in chunks])
        self.vector_store.add_chunks(chunks, embeddings)

        self._chunks = chunks
        self.bm25_retriever.index(chunks)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        logger.info(
            "Pipeline '%s' indexed %d docs into %d chunks in %.1f ms (contextual=%s)",
            self.settings.strategy,
            len(documents),
            len(chunks),
            elapsed_ms,
            self.settings.use_contextual_chunks,
        )
        return IndexStats(
            strategy=self.settings.strategy,
            chunking_mode=self.settings.chunking_mode or "fixed",
            document_count=len(documents),
            chunk_count=len(chunks),
            indexing_latency_ms=elapsed_ms,
        )

    def _run_base_retrieval(
        self,
        query: str,
        strategy: str,
        fetch_k: int,
        candidate_k: int,
        dense_weight: float,
        bm25_weight: float,
        use_hyde: bool,
        use_multi_query: bool,
    ) -> list[RetrievedChunk]:
        """Execute dense/hybrid/HyDE/multi-query candidate retrieval cleanly."""
        if strategy in {"baseline", "semantic"}:
            if use_hyde:
                base = self.hyde_retriever
            else:
                base = self.dense_retriever

            if use_multi_query:
                mq = MultiQueryRetriever(
                    base_retriever=base,
                    generator=self.generator,
                    num_queries=self.settings.multi_query_count,
                    rrf_k=self.settings.rrf_k,
                    use_llm=self.settings.use_llm_query_expansion,
                )
                return mq.retrieve(query, top_k=fetch_k, per_query_k=max(fetch_k, candidate_k))
            return base.retrieve(query, top_k=fetch_k)

        # Hybrid / Hybrid + Rerank path
        class _DynamicHybrid:
            def __init__(self, outer: RAGPipeline) -> None:
                self.outer = outer

            def retrieve(self, q: str, top_k: int = 5) -> list[RetrievedChunk]:
                eff_cand = max(top_k, candidate_k)
                if use_hyde:
                    dense_hits = self.outer.hyde_retriever.retrieve(q, top_k=eff_cand)
                else:
                    dense_hits = self.outer.dense_retriever.retrieve(q, top_k=eff_cand)
                bm25_hits = self.outer.bm25_retriever.retrieve(q, top_k=eff_cand)
                return reciprocal_rank_fusion(
                    dense_results=dense_hits,
                    bm25_results=bm25_hits,
                    rrf_k=self.outer.settings.rrf_k,
                    dense_weight=dense_weight,
                    bm25_weight=bm25_weight,
                    top_k=top_k,
                )

        dyn = _DynamicHybrid(self)
        if use_multi_query:
            mq = MultiQueryRetriever(
                base_retriever=dyn,
                generator=self.generator,
                num_queries=self.settings.multi_query_count,
                rrf_k=self.settings.rrf_k,
                use_llm=self.settings.use_llm_query_expansion,
            )
            return mq.retrieve(query, top_k=fetch_k, per_query_k=max(fetch_k, candidate_k))
        return dyn.retrieve(query, top_k=fetch_k)

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        return_decision: bool = False,
    ) -> tuple[Any, ...]:
        """Run retrieval (+ reranking when applicable).

        Returns (chunks, retrieval_ms, rerank_ms) by default, or appends
        RoutingDecision | None when `return_decision=True`.
        """
        if not self._chunks and self.vector_store.count() == 0:
            raise RuntimeError("Pipeline has no indexed documents. Call index_documents() first.")

        decision: RoutingDecision | None = None
        if self.settings.strategy == "adaptive_router":
            decision = self.router.route(query)
            active_strategy = decision.selected_strategy
            use_hyde = decision.use_hyde or self.settings.use_hyde
            use_multi_query = decision.use_multi_query or self.settings.use_multi_query
            dense_weight = decision.dense_weight
            bm25_weight = decision.bm25_weight
            base_cand_k = decision.candidate_k
        else:
            active_strategy = self.settings.strategy
            use_hyde = self.settings.use_hyde
            use_multi_query = self.settings.use_multi_query
            dense_weight = self.settings.dense_weight
            bm25_weight = self.settings.bm25_weight
            base_cand_k = self.settings.candidate_k

        effective_top_k = top_k or (
            self.settings.rerank_top_k
            if active_strategy == "hybrid_rerank"
            else self.settings.top_k
        )
        candidate_k = max(effective_top_k, base_cand_k)

        t_ret = time.perf_counter()
        if active_strategy in {"baseline", "semantic", "hybrid"}:
            results = self._run_base_retrieval(
                query=query,
                strategy=active_strategy,
                fetch_k=effective_top_k,
                candidate_k=candidate_k,
                dense_weight=dense_weight,
                bm25_weight=bm25_weight,
                use_hyde=use_hyde,
                use_multi_query=use_multi_query,
            )
            retrieval_ms = (time.perf_counter() - t_ret) * 1000.0
            if return_decision:
                return results, retrieval_ms, 0.0, decision
            return results, retrieval_ms, 0.0

        # Hybrid candidate set -> Cross-Encoder reranking
        candidates = self._run_base_retrieval(
            query=query,
            strategy="hybrid",
            fetch_k=candidate_k,
            candidate_k=candidate_k,
            dense_weight=dense_weight,
            bm25_weight=bm25_weight,
            use_hyde=use_hyde,
            use_multi_query=use_multi_query,
        )
        retrieval_ms = (time.perf_counter() - t_ret) * 1000.0

        if self.reranker is None:
            self.reranker = CrossEncoderReranker(
                model_name=self.app_config.reranking.model_name,
                batch_size=self.settings.rerank_batch_size,
                device=self.app_config.reranking.device,
                enable_cache=self.settings.enable_query_cache,
            )

        t_rerank = time.perf_counter()
        try:
            reranked = self.reranker.rerank(
                query,
                candidates,
                top_k=effective_top_k,
                batch_size=self.settings.rerank_batch_size,
                use_cache=self.settings.enable_query_cache,
            )
        except TypeError:
            # Backward-compatible support for minimal mock rerankers in tests
            reranked = self.reranker.rerank(query, candidates, top_k=effective_top_k)
        rerank_ms = (time.perf_counter() - t_rerank) * 1000.0

        if return_decision:
            return reranked, retrieval_ms, rerank_ms, decision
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
        retrieved, retrieval_ms, rerank_ms, decision = self.retrieve(
            query_text,
            top_k=top_k,
            return_decision=True,
        )

        evidence_ok, evidence_confidence, confidence_reason = assess_retrieval_confidence(
            query=query_text,
            retrieved=retrieved,
            settings=self.settings,
        )
        abstained_by_gate = False

        if generate and self.settings.enable_confidence_gating and not evidence_ok:
            from ragbench.generation import build_citations

            abstained_by_gate = True
            answer = (
                "I cannot answer this based on the provided documents. "
                f"(Confidence gate abstention: {confidence_reason}.)"
            )
            citations = build_citations(retrieved)
            gen_ms = 0.0
            prompt_tokens = 0
            completion_tokens = 0
            total_tokens = 0
            cost_usd = 0.0
            model_name = "confidence-gate"
            gen_mode = "abstained_confidence_gate"
        elif generate:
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
        meta: dict[str, Any] = {
            "strategy_label": STRATEGY_LABELS[self.settings.strategy],
            "chunking_mode": self.settings.chunking_mode,
            "generation_mode": gen_mode,
            "settings_fingerprint": self.settings.fingerprint(),
            "use_hyde": self.settings.use_hyde,
            "use_multi_query": self.settings.use_multi_query,
            "use_contextual_chunks": self.settings.use_contextual_chunks,
            "evidence_confidence": evidence_confidence,
            "evidence_sufficient": evidence_ok,
            "confidence_reason": confidence_reason,
            "abstained_by_gate": abstained_by_gate,
        }
        if decision is not None:
            meta["routing_decision"] = decision.to_dict()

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
            metadata=meta,
        )
