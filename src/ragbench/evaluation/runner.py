"""Experiment runner, persistent history storage, CSV/JSON export, and regression checks."""

from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ragbench.core.config import AppConfig, EvaluationThresholds
from ragbench.core.logging_config import get_logger
from ragbench.core.models import Document
from ragbench.evaluation.dataset import BenchmarkDataset, BenchmarkQuestion
from ragbench.evaluation.generation_metrics import (
    GenerationEvalResult,
    compute_abstention_rate,
    evaluate_generation_with_ragas,
)
from ragbench.evaluation.retrieval_metrics import (
    aggregate_retrieval_metrics,
    evaluate_retrieval_for_query,
)
from ragbench.pipeline import (
    STRATEGY_LABELS,
    PipelineSettings,
    RAGPipeline,
    StrategyName,
)

logger = get_logger(__name__)

ALL_STRATEGIES: tuple[StrategyName, ...] = (
    "baseline",
    "semantic",
    "hybrid",
    "hybrid_rerank",
)


def compute_corpus_hash(documents: list[Document]) -> str:
    """Compute a deterministic fingerprint over all ingested documents."""
    hasher = hashlib.sha256()
    for doc in sorted(documents, key=lambda d: d.filename):
        hasher.update(doc.filename.encode("utf-8"))
        hasher.update(doc.content_hash.encode("utf-8"))
    return hasher.hexdigest()[:16]


@dataclass
class OperationalMetrics:
    """Latency, token usage, indexing, and cost metrics for an experiment run."""

    indexing_latency_ms: float
    chunk_count: int
    mean_retrieval_latency_ms: float
    p95_retrieval_latency_ms: float
    mean_rerank_latency_ms: float
    mean_generation_latency_ms: float
    mean_total_latency_ms: float
    total_prompt_tokens: int
    total_completion_tokens: int
    total_tokens: int
    total_estimated_cost_usd: float


@dataclass
class QuestionEvalRecord:
    """Per-question evaluation telemetry and retrieved source diagnostics."""

    question_id: str
    category: str
    question: str
    expected_answer: str
    is_answerable: bool
    generated_answer: str
    retrieved_sources: list[dict[str, Any]]
    retrieval_metrics: dict[str, float]
    retrieval_latency_ms: float
    rerank_latency_ms: float
    generation_latency_ms: float
    total_latency_ms: float
    total_tokens: int
    estimated_cost_usd: float


@dataclass
class ExperimentResult:
    """Complete, reproducible record of a single pipeline benchmark run."""

    run_id: str
    experiment_group_id: str
    timestamp_utc: str
    config_name: str
    strategy_label: str
    dataset_name: str
    dataset_version: str
    corpus_hash: str
    embedding_model: str
    reranker_model: str
    llm_model: str
    generation_enabled: bool
    pipeline_settings: dict[str, Any]
    retrieval_metrics: dict[str, float]
    category_metrics: dict[str, dict[str, float]]
    generation_metrics: dict[str, Any]
    operational_metrics: dict[str, Any]
    per_question_results: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize ExperimentResult to a JSON-compatible dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ExperimentResult:
        """Reconstruct ExperimentResult from a parsed JSON dictionary."""
        return cls(**data)

    def save_json(self, output_dir: Path | str) -> Path:
        """Persist experiment result as JSON inside output_dir."""
        target_dir = Path(output_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        file_path = target_dir / f"{self.run_id}.json"
        file_path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        logger.info("Saved experiment result to '%s'", file_path)
        return file_path

    def per_question_dataframe(self) -> pd.DataFrame:
        """Convert per-question records into a flat Pandas DataFrame for UI/CSV export."""
        rows: list[dict[str, Any]] = []
        for rec in self.per_question_results:
            row: dict[str, Any] = {
                "run_id": self.run_id,
                "config_name": self.config_name,
                "question_id": rec["question_id"],
                "category": rec["category"],
                "is_answerable": rec["is_answerable"],
                "question": rec["question"],
                "expected_answer": rec["expected_answer"],
                "generated_answer": rec["generated_answer"],
                "retrieval_latency_ms": rec["retrieval_latency_ms"],
                "rerank_latency_ms": rec["rerank_latency_ms"],
                "total_latency_ms": rec["total_latency_ms"],
                "total_tokens": rec["total_tokens"],
                "estimated_cost_usd": rec["estimated_cost_usd"],
                "top_source": (
                    f"{rec['retrieved_sources'][0]['filename']} p.{rec['retrieved_sources'][0]['page_number']}"
                    if rec["retrieved_sources"]
                    else ""
                ),
            }
            for metric_name, val in rec.get("retrieval_metrics", {}).items():
                row[metric_name] = val
            rows.append(row)
        return pd.DataFrame(rows)


@dataclass
class QualityGateReport:
    """Result of threshold and regression verification."""

    passed: bool
    config_name: str
    checked_metrics: dict[str, float]
    threshold_violations: list[str]
    regression_violations: list[str]

    def to_dict(self) -> dict[str, Any]:
        """Serialize report to dictionary."""
        return asdict(self)

    def to_markdown(self) -> str:
        """Render a concise Markdown summary suitable for GitHub Actions job summaries."""
        status = "PASSED" if self.passed else "FAILED"
        lines = [
            f"## RAGBench Quality Gate: {status} (`{self.config_name}`)",
            "",
            "| Metric | Observed |",
            "| --- | --- |",
        ]
        for key, val in sorted(self.checked_metrics.items()):
            lines.append(f"| `{key}` | {val:.4f} |")

        if self.threshold_violations:
            lines.extend(["", "### Threshold Violations"])
            lines.extend(f"- {v}" for v in self.threshold_violations)
        if self.regression_violations:
            lines.extend(["", "### Regression Violations"])
            lines.extend(f"- {v}" for v in self.regression_violations)
        return "\n".join(lines)


def check_quality_gates(
    result: ExperimentResult,
    thresholds: EvaluationThresholds,
    baseline_result: ExperimentResult | None = None,
    max_regression_drop: float = 0.03,
) -> QualityGateReport:
    """Check mandatory retrieval thresholds and optional regression against baseline_result."""
    m = result.retrieval_metrics
    checks = [
        ("recall@5", thresholds.min_recall_at_5),
        ("precision@5", thresholds.min_precision_at_5),
        ("mrr", thresholds.min_mrr),
        ("ndcg@5", thresholds.min_ndcg_at_5),
    ]
    threshold_violations: list[str] = []
    for metric_key, min_val in checks:
        observed = m.get(metric_key)
        if observed is None:
            threshold_violations.append(f"Missing required metric '{metric_key}'.")
        elif observed < min_val:
            threshold_violations.append(
                f"{metric_key}={observed:.4f} is below required threshold {min_val:.4f}."
            )

    regression_violations: list[str] = []
    if baseline_result is not None:
        for metric_key, _ in checks:
            current_val = m.get(metric_key)
            prev_val = baseline_result.retrieval_metrics.get(metric_key)
            if current_val is not None and prev_val is not None:
                drop = prev_val - current_val
                if drop > max_regression_drop:
                    regression_violations.append(
                        f"{metric_key} regressed by {drop:.4f} "
                        f"({prev_val:.4f} -> {current_val:.4f}, max allowed drop {max_regression_drop:.4f})."
                    )

    passed = not threshold_violations and not regression_violations
    return QualityGateReport(
        passed=passed,
        config_name=result.config_name,
        checked_metrics={k: float(m[k]) for k, _ in checks if k in m},
        threshold_violations=threshold_violations,
        regression_violations=regression_violations,
    )


def load_experiment_history(results_dir: Path | str) -> list[ExperimentResult]:
    """Load all persisted JSON experiment results sorted newest first."""
    directory = Path(results_dir)
    if not directory.exists():
        return []
    results: list[ExperimentResult] = []
    for path in sorted(directory.glob("*.json")):
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if "run_id" in raw and "retrieval_metrics" in raw:
                results.append(ExperimentResult.from_dict(raw))
        except Exception as exc:
            logger.warning("Skipping unreadable experiment file '%s': %s", path, exc)
    results.sort(key=lambda r: r.timestamp_utc, reverse=True)
    return results


def summary_dataframe(results: list[ExperimentResult]) -> pd.DataFrame:
    """Create a comparison DataFrame across multiple ExperimentResult objects."""
    rows: list[dict[str, Any]] = []
    for r in results:
        rm = r.retrieval_metrics
        gm = r.generation_metrics
        om = r.operational_metrics
        rows.append(
            {
                "run_id": r.run_id,
                "timestamp_utc": r.timestamp_utc,
                "config_name": r.config_name,
                "strategy_label": r.strategy_label,
                "dataset_version": r.dataset_version,
                "precision@1": rm.get("precision@1"),
                "precision@3": rm.get("precision@3"),
                "precision@5": rm.get("precision@5"),
                "recall@1": rm.get("recall@1"),
                "recall@3": rm.get("recall@3"),
                "recall@5": rm.get("recall@5"),
                "mrr": rm.get("mrr"),
                "ndcg@5": rm.get("ndcg@5"),
                "faithfulness": gm.get("faithfulness"),
                "answer_relevancy": gm.get("answer_relevancy"),
                "context_precision": gm.get("context_precision"),
                "context_recall": gm.get("context_recall"),
                "abstention_rate": gm.get("unanswerable_abstention_rate"),
                "mean_retrieval_ms": om.get("mean_retrieval_latency_ms"),
                "mean_rerank_ms": om.get("mean_rerank_latency_ms"),
                "mean_total_ms": om.get("mean_total_latency_ms"),
                "total_tokens": om.get("total_tokens"),
                "cost_usd": om.get("total_estimated_cost_usd"),
                "chunk_count": om.get("chunk_count"),
            }
        )
    return pd.DataFrame(rows)


class ExperimentRunner:
    """Runs controlled, reproducible RAG experiments across configurations A-D."""

    def __init__(
        self,
        app_config: AppConfig,
        embedder: Any | None = None,
        reranker: Any | None = None,
        in_memory_store: bool = True,
    ) -> None:
        self.app_config = app_config
        self.embedder = embedder
        self.reranker = reranker
        self.in_memory_store = in_memory_store

    def run_single(
        self,
        strategy: StrategyName,
        documents: list[Document],
        dataset: BenchmarkDataset,
        settings_overrides: dict[str, Any] | None = None,
        run_generation: bool = False,
        run_ragas: bool = False,
        experiment_group_id: str | None = None,
        results_dir: Path | str | None = None,
    ) -> ExperimentResult:
        """Execute a single RAG configuration on the corpus and benchmark dataset."""
        overrides = settings_overrides or {}
        settings = PipelineSettings.from_app_config(strategy, self.app_config, **overrides)

        pipeline = RAGPipeline(
            settings=settings,
            app_config=self.app_config,
            embedder=self.embedder,
            reranker=self.reranker,
            in_memory_store=self.in_memory_store,
        )
        index_stats = pipeline.index_documents(documents, reset=True)

        k_values = self.app_config.evaluation.k_values
        eval_top_k = max(max(k_values), settings.top_k)

        per_question: list[QuestionEvalRecord] = []
        answerable_metrics: list[dict[str, float]] = []
        category_buckets: dict[str, list[dict[str, float]]] = {}
        ragas_samples: list[dict[str, Any]] = []
        unanswerable_answers: list[str] = []

        ret_latencies: list[float] = []
        rerank_latencies: list[float] = []
        gen_latencies: list[float] = []
        total_latencies: list[float] = []
        prompt_tokens = 0
        completion_tokens = 0
        total_tokens = 0
        total_cost = 0.0

        for question in dataset.questions:
            response = pipeline.query(
                query_text=question.question,
                top_k=eval_top_k,
                generate=run_generation,
                allow_offline_fallback=True,
            )
            ret_latencies.append(response.retrieval_latency_ms)
            rerank_latencies.append(response.rerank_latency_ms)
            gen_latencies.append(response.generation_latency_ms)
            total_latencies.append(response.total_latency_ms)
            prompt_tokens += response.prompt_tokens
            completion_tokens += response.completion_tokens
            total_tokens += response.total_tokens
            total_cost += response.estimated_cost_usd

            q_metrics: dict[str, float] = {}
            if question.is_answerable:
                q_metrics = evaluate_retrieval_for_query(
                    retrieved=response.retrieved_chunks,
                    relevant_sources=question.relevant_sources,
                    k_values=k_values,
                )
                answerable_metrics.append(q_metrics)
                category_buckets.setdefault(question.category, []).append(q_metrics)
                if run_generation and run_ragas:
                    ragas_samples.append(
                        {
                            "user_input": question.question,
                            "response": response.answer,
                            "retrieved_contexts": [
                                rc.chunk.text for rc in response.retrieved_chunks
                            ],
                            "reference": question.expected_answer,
                        }
                    )
            elif run_generation:
                unanswerable_answers.append(response.answer)

            per_question.append(
                QuestionEvalRecord(
                    question_id=question.question_id,
                    category=question.category,
                    question=question.question,
                    expected_answer=question.expected_answer,
                    is_answerable=question.is_answerable,
                    generated_answer=response.answer,
                    retrieved_sources=[
                        {
                            "rank": rc.rank,
                            "chunk_id": rc.chunk.chunk_id,
                            "filename": rc.chunk.filename,
                            "page_number": rc.chunk.page_number,
                            "score": round(rc.score, 6),
                            "retriever": rc.retriever,
                            "excerpt": rc.chunk.text[:240],
                        }
                        for rc in response.retrieved_chunks
                    ],
                    retrieval_metrics=q_metrics,
                    retrieval_latency_ms=response.retrieval_latency_ms,
                    rerank_latency_ms=response.rerank_latency_ms,
                    generation_latency_ms=response.generation_latency_ms,
                    total_latency_ms=response.total_latency_ms,
                    total_tokens=response.total_tokens,
                    estimated_cost_usd=response.estimated_cost_usd,
                )
            )

        agg_retrieval = aggregate_retrieval_metrics(answerable_metrics)
        category_agg = {
            cat: aggregate_retrieval_metrics(items)
            for cat, items in sorted(category_buckets.items())
        }

        if run_generation and run_ragas:
            gen_eval = evaluate_generation_with_ragas(
                samples=ragas_samples,
                unanswerable_answers=unanswerable_answers,
                api_key=self.app_config.generation.api_key,
                llm_model=self.app_config.generation.model_name,
                embedding_model=self.app_config.embedding.model_name,
            )
        elif run_generation:
            gen_eval = GenerationEvalResult(
                unanswerable_abstention_rate=compute_abstention_rate(
                    unanswerable_answers
                ),
                evaluator_backend="generation_only_no_ragas",
                notes="Generation ran without RAGAS LLM-judge scoring.",
            )
        else:
            gen_eval = GenerationEvalResult(
                evaluator_backend="retrieval_only",
                notes="Deterministic retrieval-only benchmark run.",
            )

        op_metrics = OperationalMetrics(
            indexing_latency_ms=index_stats.indexing_latency_ms,
            chunk_count=index_stats.chunk_count,
            mean_retrieval_latency_ms=float(np.mean(ret_latencies)) if ret_latencies else 0.0,
            p95_retrieval_latency_ms=(
                float(np.percentile(ret_latencies, 95)) if ret_latencies else 0.0
            ),
            mean_rerank_latency_ms=float(np.mean(rerank_latencies)) if rerank_latencies else 0.0,
            mean_generation_latency_ms=float(np.mean(gen_latencies)) if gen_latencies else 0.0,
            mean_total_latency_ms=float(np.mean(total_latencies)) if total_latencies else 0.0,
            total_prompt_tokens=prompt_tokens,
            total_completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            total_estimated_cost_usd=total_cost,
        )

        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        short_uid = uuid.uuid4().hex[:6]
        run_id = f"{timestamp}_{strategy}_{short_uid}"
        group_id = experiment_group_id or f"{timestamp}_{short_uid}"

        result = ExperimentResult(
            run_id=run_id,
            experiment_group_id=group_id,
            timestamp_utc=timestamp,
            config_name=strategy,
            strategy_label=STRATEGY_LABELS[strategy],
            dataset_name=dataset.dataset_name,
            dataset_version=dataset.dataset_version,
            corpus_hash=compute_corpus_hash(documents),
            embedding_model=self.app_config.embedding.model_name,
            reranker_model=(
                self.app_config.reranking.model_name
                if strategy == "hybrid_rerank"
                else "none"
            ),
            llm_model=(
                self.app_config.generation.model_name
                if run_generation and self.app_config.generation.api_key
                else "none"
            ),
            generation_enabled=run_generation,
            pipeline_settings=asdict(settings),
            retrieval_metrics=agg_retrieval,
            category_metrics=category_agg,
            generation_metrics=gen_eval.to_dict(),
            operational_metrics=asdict(op_metrics),
            per_question_results=[asdict(rec) for rec in per_question],
        )

        if results_dir is not None:
            result.save_json(results_dir)

        return result

    def run_all(
        self,
        documents: list[Document],
        dataset: BenchmarkDataset,
        strategies: tuple[StrategyName, ...] = ALL_STRATEGIES,
        settings_overrides: dict[str, Any] | None = None,
        run_generation: bool = False,
        run_ragas: bool = False,
        results_dir: Path | str | None = None,
    ) -> list[ExperimentResult]:
        """Run all requested strategies under identical corpus and question conditions."""
        if self.embedder is None:
            from ragbench.embeddings import SentenceTransformerEmbedder

            self.embedder = SentenceTransformerEmbedder.from_config(
                self.app_config.embedding
            )
            self.embedder.warmup()

        if "hybrid_rerank" in strategies and self.reranker is None:
            from ragbench.reranking import CrossEncoderReranker

            self.reranker = CrossEncoderReranker.from_config(
                self.app_config.reranking
            )
            self.reranker.warmup()

        group_id = (
            datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            + "_"
            + uuid.uuid4().hex[:6]
        )
        results: list[ExperimentResult] = []
        for strategy in strategies:
            results.append(
                self.run_single(
                    strategy=strategy,
                    documents=documents,
                    dataset=dataset,
                    settings_overrides=settings_overrides,
                    run_generation=run_generation,
                    run_ragas=run_ragas,
                    experiment_group_id=group_id,
                    results_dir=results_dir,
                )
            )
        return results
