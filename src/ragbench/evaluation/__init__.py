"""Benchmark dataset, retrieval/generation evaluation metrics, statistics, ablations, and runner."""

from ragbench.evaluation.ablation import (
    ABLATION_GROUPS,
    AblationEntry,
    AblationRunner,
    AblationStudyReport,
    AblationVariant,
    build_standard_ablation_suite,
)
from ragbench.evaluation.dataset import (
    VALID_CATEGORIES,
    VALID_DIFFICULTIES,
    BenchmarkDataset,
    BenchmarkQuestion,
    EvidenceReference,
    load_benchmark_dataset,
)
from ragbench.evaluation.generation_metrics import (
    GenerationEvalResult,
    compute_abstention_rate,
    evaluate_generation_with_ragas,
    is_abstention,
)
from ragbench.evaluation.retrieval_metrics import (
    aggregate_retrieval_metrics,
    chunk_matches_evidence,
    evaluate_retrieval_for_query,
)
from ragbench.evaluation.runner import (
    ALL_STRATEGIES,
    EXTENDED_STRATEGIES,
    ExperimentResult,
    ExperimentRunner,
    OperationalMetrics,
    QualityGateReport,
    QuestionEvalRecord,
    check_quality_gates,
    compute_corpus_hash,
    load_experiment_history,
    summary_dataframe,
)
from ragbench.evaluation.statistics import (
    ConfidenceInterval,
    LatencyPercentiles,
    bootstrap_confidence_interval,
    compute_latency_percentiles,
    compute_metric_confidence_intervals,
    summarize_repeated_runs,
)

__all__ = [
    "ABLATION_GROUPS",
    "ALL_STRATEGIES",
    "AblationEntry",
    "AblationRunner",
    "AblationStudyReport",
    "AblationVariant",
    "BenchmarkDataset",
    "BenchmarkQuestion",
    "ConfidenceInterval",
    "EXTENDED_STRATEGIES",
    "EvidenceReference",
    "ExperimentResult",
    "ExperimentRunner",
    "GenerationEvalResult",
    "LatencyPercentiles",
    "OperationalMetrics",
    "QualityGateReport",
    "QuestionEvalRecord",
    "VALID_CATEGORIES",
    "VALID_DIFFICULTIES",
    "aggregate_retrieval_metrics",
    "bootstrap_confidence_interval",
    "build_standard_ablation_suite",
    "check_quality_gates",
    "chunk_matches_evidence",
    "compute_abstention_rate",
    "compute_corpus_hash",
    "compute_latency_percentiles",
    "compute_metric_confidence_intervals",
    "evaluate_generation_with_ragas",
    "evaluate_retrieval_for_query",
    "is_abstention",
    "load_benchmark_dataset",
    "load_experiment_history",
    "summarize_repeated_runs",
    "summary_dataframe",
]
