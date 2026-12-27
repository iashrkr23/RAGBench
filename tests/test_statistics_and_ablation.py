"""Tests for statistical evaluation (bootstrap CIs, percentiles, repeated runs) and ablations."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ragbench.core.config import AppConfig
from ragbench.core.models import RetrievedChunk
from ragbench.evaluation import (
    AblationRunner,
    AblationVariant,
    ExperimentRunner,
    bootstrap_confidence_interval,
    compute_latency_percentiles,
    load_benchmark_dataset,
    summarize_repeated_runs,
)
from ragbench.ingestion import DocumentLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CORPUS_DIR = PROJECT_ROOT / "benchmarks" / "corpus"
DATASET_V1_PATH = PROJECT_ROOT / "benchmarks" / "datasets" / "ragbench_benchmark_v1.json"


class _FastEmbedder:
    def embed_texts(self, texts: list[str]) -> np.ndarray:
        rows = []
        for t in texts:
            v = np.zeros(64, dtype=np.float32)
            for tok in t.lower().split():
                v[hash(tok) % 64] += 1.0
            n = float(np.linalg.norm(v))
            rows.append(v / n if n > 0 else v)
        return np.vstack(rows)

    def embed_query(self, query: str) -> np.ndarray:
        return self.embed_texts([query])[0]


class _FastReranker:
    def rerank(self, query: str, candidates: list[RetrievedChunk], top_k: int = 5) -> list[RetrievedChunk]:
        return candidates[:top_k]


def test_bootstrap_ci_and_latency_percentiles() -> None:
    ci = bootstrap_confidence_interval([0.2, 0.4, 0.6, 0.8, 1.0], confidence=0.95, n_bootstrap=500, seed=7)
    assert ci.n == 5
    assert ci.mean == pytest.approx(0.6)
    assert 0.2 <= ci.ci_lower <= ci.mean <= ci.ci_upper <= 1.0

    ci_const = bootstrap_confidence_interval([0.5, 0.5, 0.5])
    assert ci_const.ci_lower == ci_const.ci_upper == 0.5

    perc = compute_latency_percentiles([10.0, 20.0, 30.0, 40.0, 100.0])
    assert perc.p50_ms == pytest.approx(30.0)
    assert perc.p95_ms >= 80.0
    assert perc.p99_ms >= perc.p95_ms

    rep = summarize_repeated_runs([{"mrr": 0.8}, {"mrr": 0.84}, {"mrr": 0.82}])
    assert rep["mrr"]["mean"] == pytest.approx(0.82)
    assert rep["mrr"]["n_runs"] == 3.0


def test_repeated_runs_and_ablation_runner(tmp_path: Path) -> None:
    docs = DocumentLoader().load_directory(CORPUS_DIR)
    dataset = load_benchmark_dataset(DATASET_V1_PATH)
    cfg = AppConfig()
    embedder = _FastEmbedder()
    reranker = _FastReranker()

    runner = ExperimentRunner(cfg, embedder=embedder, reranker=reranker, in_memory_store=True)
    rep = runner.run_repeated(
        strategy="hybrid",
        documents=docs,
        dataset=dataset,
        repetitions=2,
        results_dir=tmp_path,
    )
    assert rep["repetitions"] == 2
    assert len(rep["runs"]) == 2
    assert "recall@5" in rep["retrieval_summary"]
    assert rep["runs"][0].confidence_intervals["recall@5"]["n"] > 0
    assert "p99_total_latency_ms" in rep["runs"][0].operational_metrics

    ablation_runner = AblationRunner(cfg, embedder=embedder, reranker=reranker, in_memory_store=True)
    variants = [
        AblationVariant("retrieval_method", "Dense", "baseline", {"top_k": 5}),
        AblationVariant("retrieval_method", "Hybrid", "hybrid", {"top_k": 5}),
        AblationVariant("advanced_and_router", "Router", "adaptive_router", {"top_k": 5}),
    ]
    report = ablation_runner.run(docs, dataset, variants=variants, output_dir=tmp_path)
    df = report.to_dataframe()
    assert len(df) == 3
    assert "delta_ndcg@5" in df.columns
    assert (tmp_path / f"{report.study_id}.csv").exists()
    assert (tmp_path / f"{report.study_id}.json").exists()
