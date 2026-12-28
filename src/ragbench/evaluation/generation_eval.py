"""Dedicated end-to-end generation, abstention, and hallucination evaluation pipeline."""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from ragbench.core.config import AppConfig
from ragbench.core.logging_config import get_logger
from ragbench.core.models import Document
from ragbench.evaluation.dataset import BenchmarkDataset, BenchmarkQuestion
from ragbench.evaluation.generation_metrics import (
    evaluate_abstention_and_hallucination,
    evaluate_generation_with_ragas,
)
from ragbench.evaluation.retrieval_metrics import (
    aggregate_retrieval_metrics,
    evaluate_retrieval_for_query,
)
from ragbench.evaluation.runner import compute_corpus_hash
from ragbench.evaluation.statistics import compute_latency_percentiles
from ragbench.pipeline import STRATEGY_LABELS, PipelineSettings, RAGPipeline, StrategyName

logger = get_logger(__name__)


def select_representative_subset(
    dataset: BenchmarkDataset,
    max_questions: int = 35,
    seed: int = 42,
) -> BenchmarkDataset:
    """Deterministically sample a category-stratified subset preserving dataset version."""
    if max_questions <= 0:
        raise ValueError("max_questions must be positive.")
    if len(dataset.questions) <= max_questions:
        return dataset

    import random

    rng = random.Random(seed)
    by_cat: dict[str, list[BenchmarkQuestion]] = {}
    for q in dataset.questions:
        by_cat.setdefault(q.category, []).append(q)

    selected: list[BenchmarkQuestion] = []
    # Guarantee at least 2 questions per category (or all if fewer)
    remaining_slots = max_questions
    leftovers: list[BenchmarkQuestion] = []
    for cat in sorted(by_cat):
        pool = list(by_cat[cat])
        rng.shuffle(pool)
        take = min(len(pool), max(2, round(len(pool) * max_questions / len(dataset.questions))))
        selected.extend(pool[:take])
        leftovers.extend(pool[take:])

    if len(selected) > max_questions:
        # Trim proportionally while keeping at least 1 per category
        rng.shuffle(selected)
        kept: list[BenchmarkQuestion] = []
        seen_cats: set[str] = set()
        for q in selected:
            if q.category not in seen_cats:
                kept.append(q)
                seen_cats.add(q.category)
        for q in selected:
            if len(kept) >= max_questions:
                break
            if q not in kept:
                kept.append(q)
        selected = kept[:max_questions]
    elif len(selected) < max_questions and leftovers:
        rng.shuffle(leftovers)
        selected.extend(leftovers[: max_questions - len(selected)])

    # Restore original dataset order for readability
    order = {q.question_id: idx for idx, q in enumerate(dataset.questions)}
    selected.sort(key=lambda q: order.get(q.question_id, 0))

    return BenchmarkDataset(
        dataset_name=f"{dataset.dataset_name}_subset_{len(selected)}",
        dataset_version=dataset.dataset_version,
        description=(
            f"Stratified {len(selected)}-question subset of {dataset.dataset_name} "
            f"(seed={seed})."
        ),
        questions=selected,
    )


@dataclass
class GenerationSampleRecord:
    """Stored end-to-end sample record with retrieved contexts, answer, and scores."""

    question_id: str
    category: str
    question: str
    expected_answer: str
    generated_answer: str
    retrieved_contexts: list[str]
    retrieved_sources: list[dict[str, Any]]
    generation_mode: str
    evidence_confidence: float
    evidence_sufficient: bool
    abstained: bool
    partial_acknowledged: bool | None
    false_answer: bool
    false_abstention: bool
    hallucinated: bool
    faithfulness: float | None = None
    answer_relevancy: float | None = None
    context_precision: float | None = None
    context_recall: float | None = None
    answer_correctness: float | None = None
    retrieval_metrics: dict[str, float] = field(default_factory=dict)
    retrieval_latency_ms: float = 0.0
    rerank_latency_ms: float = 0.0
    generation_latency_ms: float = 0.0
    total_latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0


@dataclass
class GenerationBenchmarkReport:
    """Persisted end-to-end generation, RAGAS, abstention, and cost benchmark report."""

    run_id: str
    timestamp_utc: str
    config_name: str
    strategy_label: str
    dataset_name: str
    dataset_version: str
    subset_size: int
    corpus_hash: str
    llm_model: str
    generation_mode: str
    confidence_gating_enabled: bool
    pipeline_settings: dict[str, Any]
    retrieval_metrics: dict[str, float]
    generation_metrics: dict[str, Any]
    abstention_metrics: dict[str, Any]
    operational_metrics: dict[str, Any]
    samples: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize report to JSON-compatible dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GenerationBenchmarkReport:
        """Reconstruct GenerationBenchmarkReport from parsed JSON."""
        known = set(cls.__dataclass_fields__.keys())
        return cls(**{k: v for k, v in data.items() if k in known})

    def save_json(self, output_dir: Path | str) -> Path:
        """Persist generation evaluation JSON report."""
        target = Path(output_dir)
        target.mkdir(parents=True, exist_ok=True)
        path = target / f"{self.run_id}.json"
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        logger.info("Saved generation evaluation report to '%s'", path)
        return path

    def samples_dataframe(self) -> pd.DataFrame:
        """Return flat per-question DataFrame of answers, RAGAS scores, and abstention flags."""
        rows: list[dict[str, Any]] = []
        for s in self.samples:
            rows.append(
                {
                    "question_id": s["question_id"],
                    "category": s["category"],
                    "question": s["question"],
                    "expected_answer": s["expected_answer"],
                    "generated_answer": s["generated_answer"],
                    "generation_mode": s["generation_mode"],
                    "evidence_confidence": s["evidence_confidence"],
                    "abstained": s["abstained"],
                    "false_answer": s["false_answer"],
                    "false_abstention": s["false_abstention"],
                    "hallucinated": s["hallucinated"],
                    "faithfulness": s.get("faithfulness"),
                    "answer_relevancy": s.get("answer_relevancy"),
                    "context_precision": s.get("context_precision"),
                    "context_recall": s.get("context_recall"),
                    "answer_correctness": s.get("answer_correctness"),
                    "recall@5": (s.get("retrieval_metrics") or {}).get("recall@5"),
                    "mrr": (s.get("retrieval_metrics") or {}).get("mrr"),
                    "total_tokens": s["total_tokens"],
                    "estimated_cost_usd": s["estimated_cost_usd"],
                    "total_latency_ms": s["total_latency_ms"],
                }
            )
        return pd.DataFrame(rows)


def load_generation_reports(results_dir: Path | str) -> list[GenerationBenchmarkReport]:
    """Load persisted generation evaluation reports (`gen_eval_*.json`), newest first."""
    directory = Path(results_dir)
    if not directory.exists():
        return []
    reports: list[GenerationBenchmarkReport] = []
    for path in sorted(directory.glob("gen_eval_*.json")):
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if "abstention_metrics" in raw and "samples" in raw:
                reports.append(GenerationBenchmarkReport.from_dict(raw))
        except Exception as exc:
            logger.warning("Skipping unreadable generation report '%s': %s", path, exc)
    reports.sort(key=lambda r: r.timestamp_utc, reverse=True)
    return reports


class GenerationEvaluationRunner:
    """Runs end-to-end RAG generation, RAGAS scoring, and abstention/hallucination eval."""

    def __init__(
        self,
        app_config: AppConfig,
        embedder: Any | None = None,
        reranker: Any | None = None,
        generator: Any | None = None,
        ragas_scorer: Any | None = None,
        in_memory_store: bool = True,
    ) -> None:
        self.app_config = app_config
        self.embedder = embedder
        self.reranker = reranker
        self.generator = generator
        self.ragas_scorer = ragas_scorer
        self.in_memory_store = in_memory_store

    def run(
        self,
        strategy: StrategyName,
        documents: list[Document],
        dataset: BenchmarkDataset,
        subset_size: int = 35,
        seed: int = 42,
        settings_overrides: dict[str, Any] | None = None,
        run_ragas: bool = True,
        allow_offline_fallback: bool = True,
        output_dir: Path | str | None = None,
    ) -> GenerationBenchmarkReport:
        """Evaluate end-to-end generation on a stratified subset of the benchmark."""
        subset = select_representative_subset(dataset, max_questions=subset_size, seed=seed)
        overrides = settings_overrides or {}
        settings = PipelineSettings.from_app_config(strategy, self.app_config, **overrides)

        pipeline = RAGPipeline(
            settings=settings,
            app_config=self.app_config,
            embedder=self.embedder,
            reranker=self.reranker,
            generator=self.generator,
            in_memory_store=self.in_memory_store,
        )
        index_stats = pipeline.index_documents(documents, reset=True)

        k_values = self.app_config.evaluation.k_values
        eval_top_k = max(max(k_values), settings.top_k)

        raw_records: list[dict[str, Any]] = []
        answerable_ret_metrics: list[dict[str, float]] = []
        ragas_inputs: list[dict[str, Any]] = []
        ragas_sample_indices: list[int] = []
        unanswerable_answers: list[str] = []
        total_latencies: list[float] = []
        gen_latencies: list[float] = []
        prompt_tokens = 0
        completion_tokens = 0
        total_tokens = 0
        total_cost = 0.0
        observed_modes: set[str] = set()

        for q in subset.questions:
            resp = pipeline.query(
                q.question,
                top_k=eval_top_k,
                generate=True,
                allow_offline_fallback=allow_offline_fallback,
            )
            observed_modes.add(str(resp.metadata.get("generation_mode", "unknown")))
            total_latencies.append(resp.total_latency_ms)
            gen_latencies.append(resp.generation_latency_ms)
            prompt_tokens += resp.prompt_tokens
            completion_tokens += resp.completion_tokens
            total_tokens += resp.total_tokens
            total_cost += resp.estimated_cost_usd

            contexts = [rc.chunk.text for rc in resp.retrieved_chunks]
            q_ret: dict[str, float] = {}
            if q.is_answerable:
                q_ret = evaluate_retrieval_for_query(
                    resp.retrieved_chunks,
                    q.relevant_sources,
                    k_values=k_values,
                )
                answerable_ret_metrics.append(q_ret)
                # Score non-abstained answerable samples with RAGAS
                if not resp.metadata.get("abstained_by_gate", False):
                    ragas_sample_indices.append(len(raw_records))
                    ragas_inputs.append(
                        {
                            "user_input": q.question,
                            "response": resp.answer,
                            "retrieved_contexts": contexts,
                            "reference": q.expected_answer,
                        }
                    )
            else:
                unanswerable_answers.append(resp.answer)

            raw_records.append(
                {
                    "question_id": q.question_id,
                    "category": q.category,
                    "question": q.question,
                    "expected_answer": q.expected_answer,
                    "generated_answer": resp.answer,
                    "retrieved_contexts": contexts,
                    "retrieved_sources": [
                        {
                            "rank": rc.rank,
                            "filename": rc.chunk.filename,
                            "page_number": rc.chunk.page_number,
                            "score": round(rc.score, 6),
                            "retriever": rc.retriever,
                        }
                        for rc in resp.retrieved_chunks
                    ],
                    "generation_mode": str(resp.metadata.get("generation_mode", "unknown")),
                    "evidence_confidence": float(resp.metadata.get("evidence_confidence", 0.0)),
                    "evidence_sufficient": bool(resp.metadata.get("evidence_sufficient", True)),
                    "retrieval_metrics": q_ret,
                    "retrieval_latency_ms": resp.retrieval_latency_ms,
                    "rerank_latency_ms": resp.rerank_latency_ms,
                    "generation_latency_ms": resp.generation_latency_ms,
                    "total_latency_ms": resp.total_latency_ms,
                    "prompt_tokens": resp.prompt_tokens,
                    "completion_tokens": resp.completion_tokens,
                    "total_tokens": resp.total_tokens,
                    "estimated_cost_usd": resp.estimated_cost_usd,
                }
            )

        if run_ragas:
            gen_eval = evaluate_generation_with_ragas(
                samples=ragas_inputs,
                unanswerable_answers=unanswerable_answers,
                api_key=self.app_config.generation.api_key,
                llm_model=self.app_config.generation.model_name,
                embedding_model=self.app_config.embedding.model_name,
                scorer_fn=self.ragas_scorer,
            )
            for rec_idx, score_row in zip(ragas_sample_indices, gen_eval.per_sample_scores):
                raw_records[rec_idx].update(score_row)
        else:
            from ragbench.evaluation.generation_metrics import GenerationEvalResult, compute_abstention_rate

            gen_eval = GenerationEvalResult(
                unanswerable_abstention_rate=compute_abstention_rate(unanswerable_answers),
                sample_count=len(ragas_inputs),
                evaluator_backend="disabled_by_flag",
                notes="RAGAS scoring skipped (run_ragas=False).",
            )

        abs_metrics, annotated_records = evaluate_abstention_and_hallucination(raw_records)
        gen_eval.abstention_precision = abs_metrics.abstention_precision
        gen_eval.abstention_recall = abs_metrics.abstention_recall
        gen_eval.false_answer_rate = abs_metrics.false_answer_rate
        gen_eval.hallucination_rate = abs_metrics.hallucination_rate
        gen_eval.partial_acknowledgment_rate = abs_metrics.partial_acknowledgment_rate

        samples_out = [
            asdict(
                GenerationSampleRecord(
                    **{
                        k: v
                        for k, v in rec.items()
                        if k in GenerationSampleRecord.__dataclass_fields__
                    }
                )
            )
            for rec in annotated_records
        ]

        total_stats = compute_latency_percentiles(total_latencies)
        gen_stats = compute_latency_percentiles(gen_latencies)
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        run_id = f"gen_eval_{timestamp}_{strategy}_{uuid.uuid4().hex[:6]}"
        gen_mode_label = (
            "gemini"
            if "gemini" in observed_modes
            else ("abstained_gated" if observed_modes == {"abstained_confidence_gate"} else ",".join(sorted(observed_modes)))
        )

        report = GenerationBenchmarkReport(
            run_id=run_id,
            timestamp_utc=timestamp,
            config_name=strategy,
            strategy_label=STRATEGY_LABELS[strategy],
            dataset_name=subset.dataset_name,
            dataset_version=subset.dataset_version,
            subset_size=len(subset.questions),
            corpus_hash=compute_corpus_hash(documents),
            llm_model=(
                self.app_config.generation.model_name
                if self.app_config.generation.api_key
                else "offline-extractive"
            ),
            generation_mode=gen_mode_label,
            confidence_gating_enabled=settings.enable_confidence_gating,
            pipeline_settings=asdict(settings),
            retrieval_metrics=aggregate_retrieval_metrics(answerable_ret_metrics),
            generation_metrics={
                k: v for k, v in gen_eval.to_dict().items() if k != "per_sample_scores"
            },
            abstention_metrics=abs_metrics.to_dict(),
            operational_metrics={
                "indexing_latency_ms": index_stats.indexing_latency_ms,
                "chunk_count": index_stats.chunk_count,
                "mean_generation_latency_ms": gen_stats.mean_ms,
                "p50_total_latency_ms": total_stats.p50_ms,
                "p95_total_latency_ms": total_stats.p95_ms,
                "p99_total_latency_ms": total_stats.p99_ms,
                "total_prompt_tokens": prompt_tokens,
                "total_completion_tokens": completion_tokens,
                "total_tokens": total_tokens,
                "total_estimated_cost_usd": total_cost,
            },
            samples=samples_out,
        )
        if output_dir is not None:
            report.save_json(output_dir)
        return report
