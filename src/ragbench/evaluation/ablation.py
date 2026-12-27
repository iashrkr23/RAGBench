"""Controlled ablation study framework for RAGBench."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from ragbench.core.config import AppConfig
from ragbench.core.logging_config import get_logger
from ragbench.core.models import Document
from ragbench.evaluation.dataset import BenchmarkDataset
from ragbench.evaluation.runner import ExperimentResult, ExperimentRunner
from ragbench.pipeline import StrategyName

logger = get_logger(__name__)

ABLATION_GROUPS: tuple[str, ...] = (
    "retrieval_method",
    "reranking_impact",
    "chunking_strategy",
    "chunk_size_overlap",
    "top_k_candidate_k",
    "advanced_and_router",
    "rerank_performance",
)


@dataclass(frozen=True)
class AblationVariant:
    """Single controlled experimental configuration inside an ablation study."""

    study_group: str
    variant_name: str
    strategy: StrategyName
    overrides: dict[str, Any] = field(default_factory=dict)
    description: str = ""


@dataclass
class AblationEntry:
    """Measured outcome of one AblationVariant."""

    study_group: str
    variant_name: str
    strategy: str
    description: str
    settings: dict[str, Any]
    retrieval_metrics: dict[str, float]
    confidence_intervals: dict[str, dict[str, Any]]
    operational_metrics: dict[str, Any]
    delta_vs_group_baseline: dict[str, float] = field(default_factory=dict)


@dataclass
class AblationStudyReport:
    """Complete reproducible report across one or more ablation groups."""

    study_id: str
    timestamp_utc: str
    dataset_name: str
    dataset_version: str
    corpus_hash: str
    entries: list[AblationEntry]

    def to_dataframe(self) -> pd.DataFrame:
        """Flatten ablation entries into a comparison DataFrame."""
        rows: list[dict[str, Any]] = []
        for e in self.entries:
            rm = e.retrieval_metrics
            om = e.operational_metrics
            ci = e.confidence_intervals
            rows.append(
                {
                    "study_group": e.study_group,
                    "variant_name": e.variant_name,
                    "strategy": e.strategy,
                    "description": e.description,
                    "chunk_count": om.get("chunk_count"),
                    "precision@5": rm.get("precision@5"),
                    "recall@5": rm.get("recall@5"),
                    "mrr": rm.get("mrr"),
                    "ndcg@5": rm.get("ndcg@5"),
                    "delta_recall@5": e.delta_vs_group_baseline.get("recall@5", 0.0),
                    "delta_mrr": e.delta_vs_group_baseline.get("mrr", 0.0),
                    "delta_ndcg@5": e.delta_vs_group_baseline.get("ndcg@5", 0.0),
                    "ndcg@5_ci_low": (ci.get("ndcg@5") or {}).get("ci_lower"),
                    "ndcg@5_ci_high": (ci.get("ndcg@5") or {}).get("ci_upper"),
                    "p50_total_ms": om.get("p50_total_latency_ms"),
                    "p95_total_ms": om.get("p95_total_latency_ms"),
                    "p99_total_ms": om.get("p99_total_latency_ms"),
                    "mean_total_ms": om.get("mean_total_latency_ms"),
                    "mean_rerank_ms": om.get("mean_rerank_latency_ms"),
                    "rerank_cache_hit_rate": om.get("rerank_cache_hit_rate", 0.0),
                }
            )
        return pd.DataFrame(rows)

    def save(self, output_dir: Path | str) -> tuple[Path, Path]:
        """Persist ablation study JSON and CSV summary."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        json_path = out / f"{self.study_id}.json"
        csv_path = out / f"{self.study_id}.csv"
        json_path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
        self.to_dataframe().to_csv(csv_path, index=False)
        return json_path, csv_path


def build_standard_ablation_suite(
    groups: tuple[str, ...] = ABLATION_GROUPS,
) -> list[AblationVariant]:
    """Build standard controlled ablation variants with single-factor isolation."""
    variants: list[AblationVariant] = []

    if "retrieval_method" in groups:
        variants.extend(
            [
                AblationVariant(
                    "retrieval_method",
                    "Dense Only (Baseline)",
                    "baseline",
                    {"chunk_size": 512, "chunk_overlap": 64, "top_k": 5},
                    "Fixed 512/64 chunks, dense vector cosine Top-5.",
                ),
                AblationVariant(
                    "retrieval_method",
                    "BM25 Lexical Only",
                    "hybrid",
                    {
                        "chunk_size": 512,
                        "chunk_overlap": 64,
                        "top_k": 5,
                        "dense_weight": 0.0,
                        "bm25_weight": 1.0,
                    },
                    "Fixed 512/64 chunks, BM25-only (dense_weight=0.0).",
                ),
                AblationVariant(
                    "retrieval_method",
                    "Hybrid RRF (50/50)",
                    "hybrid",
                    {
                        "chunk_size": 512,
                        "chunk_overlap": 64,
                        "top_k": 5,
                        "dense_weight": 0.5,
                        "bm25_weight": 0.5,
                    },
                    "Fixed 512/64 chunks, Dense + BM25 RRF fusion.",
                ),
            ]
        )

    if "reranking_impact" in groups:
        variants.extend(
            [
                AblationVariant(
                    "reranking_impact",
                    "Hybrid RRF (No Rerank)",
                    "hybrid",
                    {"top_k": 5, "candidate_k": 20},
                    "Two-signal RRF Top-5 without Cross-Encoder.",
                ),
                AblationVariant(
                    "reranking_impact",
                    "Hybrid + Cross-Encoder (cand=20)",
                    "hybrid_rerank",
                    {"top_k": 5, "candidate_k": 20, "rerank_top_k": 5},
                    "Hybrid candidate_k=20 reranked to Top-5.",
                ),
            ]
        )

    if "chunking_strategy" in groups:
        variants.extend(
            [
                AblationVariant(
                    "chunking_strategy",
                    "Fixed Recursive (512/64)",
                    "baseline",
                    {"chunking_mode": "fixed", "chunk_size": 512, "chunk_overlap": 64},
                    "Dense retrieval over fixed recursive chunks.",
                ),
                AblationVariant(
                    "chunking_strategy",
                    "Semantic Similarity (thresh=0.75)",
                    "semantic",
                    {"chunking_mode": "semantic", "semantic_similarity_threshold": 0.75},
                    "Dense retrieval over semantic boundary chunks.",
                ),
            ]
        )

    if "chunk_size_overlap" in groups:
        variants.extend(
            [
                AblationVariant(
                    "chunk_size_overlap",
                    "Fixed 256 / Overlap 32",
                    "hybrid",
                    {"chunk_size": 256, "chunk_overlap": 32},
                    "Fine-grained chunks with Hybrid RRF.",
                ),
                AblationVariant(
                    "chunk_size_overlap",
                    "Fixed 512 / Overlap 64",
                    "hybrid",
                    {"chunk_size": 512, "chunk_overlap": 64},
                    "Default medium chunks with Hybrid RRF.",
                ),
                AblationVariant(
                    "chunk_size_overlap",
                    "Fixed 1024 / Overlap 128",
                    "hybrid",
                    {"chunk_size": 1024, "chunk_overlap": 128},
                    "Coarse chunks with Hybrid RRF.",
                ),
            ]
        )

    if "top_k_candidate_k" in groups:
        variants.extend(
            [
                AblationVariant(
                    "top_k_candidate_k",
                    "Rerank cand=10 -> top=5",
                    "hybrid_rerank",
                    {"top_k": 5, "rerank_top_k": 5, "candidate_k": 10},
                    "Smaller candidate pool for lower latency.",
                ),
                AblationVariant(
                    "top_k_candidate_k",
                    "Rerank cand=20 -> top=5",
                    "hybrid_rerank",
                    {"top_k": 5, "rerank_top_k": 5, "candidate_k": 20},
                    "Default candidate pool.",
                ),
                AblationVariant(
                    "top_k_candidate_k",
                    "Rerank cand=30 -> top=5",
                    "hybrid_rerank",
                    {"top_k": 5, "rerank_top_k": 5, "candidate_k": 30},
                    "Expanded candidate pool for higher recall ceiling.",
                ),
                AblationVariant(
                    "top_k_candidate_k",
                    "Hybrid top_k=3 (cand=20)",
                    "hybrid",
                    {"top_k": 3, "candidate_k": 20},
                    "Tight Top-3 cutoff without reranking.",
                ),
                AblationVariant(
                    "top_k_candidate_k",
                    "Hybrid top_k=10 (cand=20)",
                    "hybrid",
                    {"top_k": 10, "candidate_k": 20},
                    "Wide Top-10 cutoff without reranking.",
                ),
            ]
        )

    if "advanced_and_router" in groups:
        variants.extend(
            [
                AblationVariant(
                    "advanced_and_router",
                    "Standard Hybrid + Rerank",
                    "hybrid_rerank",
                    {},
                    "Fixed Config D baseline for advanced retrieval comparison.",
                ),
                AblationVariant(
                    "advanced_and_router",
                    "HyDE + Hybrid Rerank",
                    "hybrid_rerank",
                    {"use_hyde": True},
                    "Blends query + hypothetical document embeddings.",
                ),
                AblationVariant(
                    "advanced_and_router",
                    "Multi-Query + Hybrid Rerank",
                    "hybrid_rerank",
                    {"use_multi_query": True},
                    "Decomposes/reformulates queries into 3 sub-queries fused via RRF.",
                ),
                AblationVariant(
                    "advanced_and_router",
                    "Contextual + Hybrid Rerank",
                    "hybrid_rerank",
                    {"use_contextual_chunks": True},
                    "Prepends document/section structural provenance to chunks.",
                ),
                AblationVariant(
                    "advanced_and_router",
                    "Adaptive Retrieval Router",
                    "adaptive_router",
                    {},
                    "Dynamically routes queries by complexity/identifiers.",
                ),
            ]
        )

    if "rerank_performance" in groups:
        variants.extend(
            [
                AblationVariant(
                    "rerank_performance",
                    "Rerank batch=8 (uncached)",
                    "hybrid_rerank",
                    {"rerank_batch_size": 8, "enable_query_cache": False, "candidate_k": 20},
                    "Small Cross-Encoder batch size without cache.",
                ),
                AblationVariant(
                    "rerank_performance",
                    "Rerank batch=32 (uncached)",
                    "hybrid_rerank",
                    {"rerank_batch_size": 32, "enable_query_cache": False, "candidate_k": 20},
                    "Batched Cross-Encoder inference without cache.",
                ),
                AblationVariant(
                    "rerank_performance",
                    "Rerank batch=32 (warm cache)",
                    "hybrid_rerank",
                    {"rerank_batch_size": 32, "enable_query_cache": True, "candidate_k": 20},
                    "Batched Cross-Encoder with LRU pair cache.",
                ),
            ]
        )

    return variants


class AblationRunner:
    """Executes controlled single-factor ablation studies on a fixed corpus and dataset."""

    def __init__(
        self,
        app_config: AppConfig,
        embedder: Any | None = None,
        reranker: Any | None = None,
        in_memory_store: bool = True,
    ) -> None:
        self.runner = ExperimentRunner(
            app_config=app_config,
            embedder=embedder,
            reranker=reranker,
            in_memory_store=in_memory_store,
        )

    def run(
        self,
        documents: list[Document],
        dataset: BenchmarkDataset,
        variants: list[AblationVariant] | None = None,
        groups: tuple[str, ...] = ABLATION_GROUPS,
        output_dir: Path | str | None = None,
    ) -> AblationStudyReport:
        """Run all requested ablation variants and compute within-group deltas."""
        active_variants = variants or build_standard_ablation_suite(groups=groups)
        strategies = tuple({v.strategy for v in active_variants})
        self.runner._warmup_models(strategies)

        raw_results: list[tuple[AblationVariant, ExperimentResult]] = []
        for variant in active_variants:
            logger.info(
                "Running ablation [%s] -> %s", variant.study_group, variant.variant_name
            )
            res = self.runner.run_single(
                strategy=variant.strategy,
                documents=documents,
                dataset=dataset,
                settings_overrides=variant.overrides,
                run_generation=False,
                run_label=f"{variant.study_group}: {variant.variant_name}",
                reset_caches=True,
            )
            raw_results.append((variant, res))

        group_baselines: dict[str, dict[str, float]] = {}
        entries: list[AblationEntry] = []
        for variant, res in raw_results:
            if variant.study_group not in group_baselines:
                group_baselines[variant.study_group] = res.retrieval_metrics

            base_m = group_baselines[variant.study_group]
            deltas = {
                k: float(res.retrieval_metrics.get(k, 0.0) - base_m.get(k, 0.0))
                for k in ("precision@5", "recall@5", "mrr", "ndcg@5")
                if k in res.retrieval_metrics
            }
            entries.append(
                AblationEntry(
                    study_group=variant.study_group,
                    variant_name=variant.variant_name,
                    strategy=variant.strategy,
                    description=variant.description,
                    settings=res.pipeline_settings,
                    retrieval_metrics=res.retrieval_metrics,
                    confidence_intervals=res.confidence_intervals,
                    operational_metrics=res.operational_metrics,
                    delta_vs_group_baseline=deltas,
                )
            )

        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        report = AblationStudyReport(
            study_id=f"ablation_{timestamp}",
            timestamp_utc=timestamp,
            dataset_name=dataset.dataset_name,
            dataset_version=dataset.dataset_version,
            corpus_hash=raw_results[0][1].corpus_hash if raw_results else "",
            entries=entries,
        )
        if output_dir is not None:
            report.save(output_dir)
        return report
