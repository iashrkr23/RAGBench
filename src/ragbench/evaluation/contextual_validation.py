"""Controlled validation of Contextual Retrieval isolating indexing, cold, and warm latency."""

from __future__ import annotations

import json
import platform
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from ragbench.core.config import AppConfig
from ragbench.core.logging_config import get_logger
from ragbench.core.models import Document
from ragbench.evaluation.dataset import BenchmarkDataset
from ragbench.evaluation.retrieval_metrics import (
    aggregate_retrieval_metrics,
    evaluate_retrieval_for_query,
)
from ragbench.evaluation.runner import compute_corpus_hash
from ragbench.evaluation.statistics import (
    compute_latency_percentiles,
    compute_metric_confidence_intervals,
)
from ragbench.pipeline import PipelineSettings, RAGPipeline, StrategyName

logger = get_logger(__name__)


def _hardware_profile(device: str) -> dict[str, Any]:
    profile: dict[str, Any] = {
        "device": device,
        "platform": platform.platform(),
        "python_version": platform.python_version(),
    }
    try:
        import torch

        profile["torch_version"] = torch.__version__
        profile["cuda_available"] = bool(torch.cuda.is_available())
        profile["cpu_threads"] = int(torch.get_num_threads())
    except Exception:
        pass
    return profile


@dataclass
class ContextualVariantResult:
    """Measured retrieval accuracy plus separate indexing, cold, and warm query latency."""

    label: str
    strategy: str
    use_contextual_chunks: bool
    chunk_count: int
    indexing_latency_ms: float
    retrieval_metrics: dict[str, float]
    confidence_intervals: dict[str, dict[str, Any]]
    cold_query_latency_ms: dict[str, float]
    warm_query_latency_ms: dict[str, float]
    warm_embed_cache_hit_rate: float
    warm_rerank_cache_hit_rate: float
    settings: dict[str, Any]
    per_question_ndcg5: dict[str, float] = field(default_factory=dict)
    per_question_recall5: dict[str, float] = field(default_factory=dict)


@dataclass
class PairedComparisonSummary:
    """Paired question-level win/tie/loss analysis for Standard vs Contextual."""

    pair_name: str
    standard_label: str
    contextual_label: str
    delta_precision_at_5: float
    delta_recall_at_5: float
    delta_mrr: float
    delta_ndcg_at_5: float
    indexing_overhead_ms: float
    cold_p50_delta_ms: float
    warm_p50_delta_ms: float
    ndcg5_improved_count: int
    ndcg5_tied_count: int
    ndcg5_regressed_count: int
    improved_question_ids: list[str] = field(default_factory=list)
    regressed_question_ids: list[str] = field(default_factory=list)


@dataclass
class ContextualValidationReport:
    """Reproducible verification report comparing Standard vs Contextual Retrieval."""

    validation_id: str
    timestamp_utc: str
    dataset_name: str
    dataset_version: str
    question_count: int
    answerable_count: int
    corpus_hash: str
    shared_conditions: dict[str, Any]
    hardware_profile: dict[str, Any]
    variants: list[ContextualVariantResult]
    paired_comparisons: list[PairedComparisonSummary]

    def to_dataframe(self) -> pd.DataFrame:
        """Flatten variant metrics and separated latencies into a DataFrame."""
        rows: list[dict[str, Any]] = []
        for v in self.variants:
            rm = v.retrieval_metrics
            rows.append(
                {
                    "label": v.label,
                    "strategy": v.strategy,
                    "contextual": v.use_contextual_chunks,
                    "chunk_count": v.chunk_count,
                    "indexing_ms": round(v.indexing_latency_ms, 2),
                    "precision@5": rm.get("precision@5"),
                    "recall@5": rm.get("recall@5"),
                    "mrr": rm.get("mrr"),
                    "ndcg@5": rm.get("ndcg@5"),
                    "cold_p50_ms": round(v.cold_query_latency_ms.get("p50_ms", 0.0), 2),
                    "cold_p95_ms": round(v.cold_query_latency_ms.get("p95_ms", 0.0), 2),
                    "cold_p99_ms": round(v.cold_query_latency_ms.get("p99_ms", 0.0), 2),
                    "warm_p50_ms": round(v.warm_query_latency_ms.get("p50_ms", 0.0), 2),
                    "warm_p95_ms": round(v.warm_query_latency_ms.get("p95_ms", 0.0), 2),
                    "warm_p99_ms": round(v.warm_query_latency_ms.get("p99_ms", 0.0), 2),
                    "warm_rerank_cache_hit": round(v.warm_rerank_cache_hit_rate, 4),
                }
            )
        return pd.DataFrame(rows)

    def save_json(self, output_dir: Path | str) -> Path:
        """Persist validation report to JSON."""
        target = Path(output_dir)
        target.mkdir(parents=True, exist_ok=True)
        path = target / f"{self.validation_id}.json"
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
        return path


def _evaluate_variant(
    label: str,
    strategy: StrategyName,
    use_contextual: bool,
    app_config: AppConfig,
    documents: list[Document],
    dataset: BenchmarkDataset,
    embedder: Any,
    reranker: Any | None,
    overrides: dict[str, Any],
) -> ContextualVariantResult:
    settings = PipelineSettings.from_app_config(
        strategy,
        app_config,
        use_contextual_chunks=use_contextual,
        enable_query_cache=True,
        **overrides,
    )

    if hasattr(embedder, "reset_cache"):
        embedder.reset_cache()
    if reranker is not None and hasattr(reranker, "reset_cache"):
        reranker.reset_cache()

    pipeline = RAGPipeline(
        settings=settings,
        app_config=app_config,
        embedder=embedder,
        reranker=reranker,
        in_memory_store=True,
    )
    index_stats = pipeline.index_documents(documents, reset=True)

    # Clear query cache after semantic/contextual indexing so cold pass starts cleanly
    if hasattr(embedder, "reset_cache"):
        embedder.reset_cache()
    if reranker is not None and hasattr(reranker, "reset_cache"):
        reranker.reset_cache()

    k_values = app_config.evaluation.k_values
    eval_top_k = max(max(k_values), settings.top_k)

    # 1. Cold pass (empty query/rerank cache)
    cold_latencies: list[float] = []
    answerable_metrics: list[dict[str, float]] = []
    q_ndcg5: dict[str, float] = {}
    q_recall5: dict[str, float] = {}

    for q in dataset.questions:
        resp = pipeline.query(q.question, top_k=eval_top_k, generate=False)
        cold_latencies.append(resp.total_latency_ms)
        if q.is_answerable:
            qm = evaluate_retrieval_for_query(
                resp.retrieved_chunks, q.relevant_sources, k_values=k_values
            )
            answerable_metrics.append(qm)
            q_ndcg5[q.question_id] = float(qm.get("ndcg@5", 0.0))
            q_recall5[q.question_id] = float(qm.get("recall@5", 0.0))

    # 2. Warm pass (same indexed pipeline, populated caches)
    if hasattr(embedder, "cache_hits"):
        embedder.cache_hits = 0
        embedder.cache_misses = 0
    if reranker is not None and hasattr(reranker, "cache_hits"):
        reranker.cache_hits = 0
        reranker.cache_misses = 0

    warm_latencies: list[float] = []
    for q in dataset.questions:
        resp_w = pipeline.query(q.question, top_k=eval_top_k, generate=False)
        warm_latencies.append(resp_w.total_latency_ms)

    emb_hit = (
        float(embedder.cache_stats().get("hit_rate", 0.0))
        if hasattr(embedder, "cache_stats")
        else 0.0
    )
    rerank_hit = (
        float(reranker.cache_stats().get("hit_rate", 0.0))
        if reranker is not None and hasattr(reranker, "cache_stats")
        else 0.0
    )

    return ContextualVariantResult(
        label=label,
        strategy=strategy,
        use_contextual_chunks=use_contextual,
        chunk_count=index_stats.chunk_count,
        indexing_latency_ms=index_stats.indexing_latency_ms,
        retrieval_metrics=aggregate_retrieval_metrics(answerable_metrics),
        confidence_intervals=compute_metric_confidence_intervals(answerable_metrics),
        cold_query_latency_ms=compute_latency_percentiles(cold_latencies).to_dict(),
        warm_query_latency_ms=compute_latency_percentiles(warm_latencies).to_dict(),
        warm_embed_cache_hit_rate=emb_hit,
        warm_rerank_cache_hit_rate=rerank_hit,
        settings=asdict(settings),
        per_question_ndcg5=q_ndcg5,
        per_question_recall5=q_recall5,
    )


def _compare_pair(
    pair_name: str,
    standard: ContextualVariantResult,
    contextual: ContextualVariantResult,
) -> PairedComparisonSummary:
    improved: list[str] = []
    tied: list[str] = []
    regressed: list[str] = []
    for qid, std_val in standard.per_question_ndcg5.items():
        ctx_val = contextual.per_question_ndcg5.get(qid, std_val)
        if ctx_val > std_val + 1e-9:
            improved.append(qid)
        elif ctx_val < std_val - 1e-9:
            regressed.append(qid)
        else:
            tied.append(qid)

    sm = standard.retrieval_metrics
    cm = contextual.retrieval_metrics
    return PairedComparisonSummary(
        pair_name=pair_name,
        standard_label=standard.label,
        contextual_label=contextual.label,
        delta_precision_at_5=float(cm.get("precision@5", 0.0) - sm.get("precision@5", 0.0)),
        delta_recall_at_5=float(cm.get("recall@5", 0.0) - sm.get("recall@5", 0.0)),
        delta_mrr=float(cm.get("mrr", 0.0) - sm.get("mrr", 0.0)),
        delta_ndcg_at_5=float(cm.get("ndcg@5", 0.0) - sm.get("ndcg@5", 0.0)),
        indexing_overhead_ms=contextual.indexing_latency_ms - standard.indexing_latency_ms,
        cold_p50_delta_ms=(
            contextual.cold_query_latency_ms.get("p50_ms", 0.0)
            - standard.cold_query_latency_ms.get("p50_ms", 0.0)
        ),
        warm_p50_delta_ms=(
            contextual.warm_query_latency_ms.get("p50_ms", 0.0)
            - standard.warm_query_latency_ms.get("p50_ms", 0.0)
        ),
        ndcg5_improved_count=len(improved),
        ndcg5_tied_count=len(tied),
        ndcg5_regressed_count=len(regressed),
        improved_question_ids=improved,
        regressed_question_ids=regressed,
    )


def validate_contextual_retrieval(
    app_config: AppConfig,
    documents: list[Document],
    dataset: BenchmarkDataset,
    embedder: Any | None = None,
    reranker: Any | None = None,
    overrides: dict[str, Any] | None = None,
    include_rerank_pair: bool = True,
    output_dir: Path | str | None = None,
) -> ContextualValidationReport:
    """Run controlled Standard vs Contextual validation under identical corpus/question/cache conditions."""
    if embedder is None:
        from ragbench.embeddings import SentenceTransformerEmbedder

        embedder = SentenceTransformerEmbedder.from_config(app_config.embedding)
        embedder.warmup()

    if include_rerank_pair and reranker is None:
        from ragbench.reranking import CrossEncoderReranker

        reranker = CrossEncoderReranker.from_config(app_config.reranking)
        reranker.warmup()

    eff_overrides = overrides or {}
    variants: list[ContextualVariantResult] = []
    pairs: list[PairedComparisonSummary] = []

    std_hyb = _evaluate_variant(
        "Standard Hybrid RRF", "hybrid", False, app_config, documents, dataset, embedder, None, eff_overrides
    )
    ctx_hyb = _evaluate_variant(
        "Contextual Hybrid RRF", "hybrid", True, app_config, documents, dataset, embedder, None, eff_overrides
    )
    variants.extend([std_hyb, ctx_hyb])
    pairs.append(_compare_pair("Hybrid RRF", std_hyb, ctx_hyb))

    if include_rerank_pair:
        std_rerank = _evaluate_variant(
            "Standard Hybrid + Rerank",
            "hybrid_rerank",
            False,
            app_config,
            documents,
            dataset,
            embedder,
            reranker,
            eff_overrides,
        )
        ctx_rerank = _evaluate_variant(
            "Contextual Hybrid + Rerank",
            "hybrid_rerank",
            True,
            app_config,
            documents,
            dataset,
            embedder,
            reranker,
            eff_overrides,
        )
        variants.extend([std_rerank, ctx_rerank])
        pairs.append(_compare_pair("Hybrid + Cross-Encoder Rerank", std_rerank, ctx_rerank))

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    device_name = str(getattr(embedder, "device", "cpu"))
    report = ContextualValidationReport(
        validation_id=f"contextual_validation_{timestamp}",
        timestamp_utc=timestamp,
        dataset_name=dataset.dataset_name,
        dataset_version=dataset.dataset_version,
        question_count=len(dataset.questions),
        answerable_count=len(dataset.answerable_questions),
        corpus_hash=compute_corpus_hash(documents),
        shared_conditions={
            "chunk_size": eff_overrides.get("chunk_size", app_config.chunking.chunk_size),
            "chunk_overlap": eff_overrides.get("chunk_overlap", app_config.chunking.chunk_overlap),
            "top_k": eff_overrides.get("top_k", app_config.retrieval.top_k),
            "candidate_k": eff_overrides.get("candidate_k", app_config.retrieval.candidate_k),
            "rerank_batch_size": eff_overrides.get("rerank_batch_size", app_config.reranking.batch_size),
            "embedding_model": app_config.embedding.model_name,
            "reranker_model": app_config.reranking.model_name if include_rerank_pair else "none",
            "raw_text_evidence_check": True,
        },
        hardware_profile=_hardware_profile(device_name),
        variants=variants,
        paired_comparisons=pairs,
    )
    if output_dir is not None:
        report.save_json(output_dir)
    return report
