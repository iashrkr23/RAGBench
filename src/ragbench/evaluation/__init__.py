"""Benchmark dataset, retrieval/generation evaluation metrics, and experiment runner."""

from ragbench.evaluation.dataset import (
    VALID_CATEGORIES,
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

__all__ = [
    "ALL_STRATEGIES",
    "BenchmarkDataset",
    "BenchmarkQuestion",
    "EvidenceReference",
    "ExperimentResult",
    "ExperimentRunner",
    "GenerationEvalResult",
    "OperationalMetrics",
    "QualityGateReport",
    "QuestionEvalRecord",
    "VALID_CATEGORIES",
    "aggregate_retrieval_metrics",
    "check_quality_gates",
    "chunk_matches_evidence",
    "compute_abstention_rate",
    "compute_corpus_hash",
    "evaluate_generation_with_ragas",
    "evaluate_retrieval_for_query",
    "is_abstention",
    "load_benchmark_dataset",
    "load_experiment_history",
    "summary_dataframe",
]
