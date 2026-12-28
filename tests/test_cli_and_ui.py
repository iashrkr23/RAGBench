"""Smoke tests for CLI runner, ablation CLI, and Streamlit dashboard charts/helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ragbench import cli
from ragbench.core.config import AppConfig
from ragbench.core.models import RetrievedChunk
from ragbench.evaluation import (
    AblationRunner,
    AblationVariant,
    ExperimentRunner,
    GenerationBenchmarkReport,
    load_benchmark_dataset,
    summary_dataframe,
)
from ragbench.ingestion import DocumentLoader
from ragbench.ui import app as ui_app
from ragbench.ui import charts as ui_charts

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CORPUS_DIR = PROJECT_ROOT / "benchmarks" / "corpus"
DATASET_PATH = PROJECT_ROOT / "benchmarks" / "datasets" / "ragbench_benchmark_v1.json"


class _SmokeEmbedder:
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


class _SmokeReranker:
    def rerank(self, query: str, candidates: list[RetrievedChunk], top_k: int = 5) -> list[RetrievedChunk]:
        return candidates[:top_k]


def test_ui_charts_and_evidence_highlighter(tmp_path: Path) -> None:
    docs = DocumentLoader().load_directory(CORPUS_DIR)
    dataset = load_benchmark_dataset(DATASET_PATH)
    cfg = AppConfig()
    runner = ExperimentRunner(
        app_config=cfg,
        embedder=_SmokeEmbedder(),
        reranker=_SmokeReranker(),
        in_memory_store=True,
    )
    results = runner.run_all(
        documents=docs,
        dataset=dataset,
        strategies=("baseline", "hybrid"),
        results_dir=tmp_path,
    )
    df = summary_dataframe(results)
    assert ui_charts.retrieval_comparison_chart(df).to_dict()["mark"]
    assert ui_charts.latency_breakdown_chart(df).to_dict()["mark"]
    assert ui_charts.category_performance_chart(results).to_dict()["mark"]
    assert ui_charts.history_trend_chart(df).to_dict()["mark"]
    assert ui_charts.confidence_interval_chart(results).to_dict()
    assert ui_charts.accuracy_latency_scatter_chart(df).to_dict()

    ab_runner = AblationRunner(cfg, embedder=_SmokeEmbedder(), reranker=_SmokeReranker(), in_memory_store=True)
    ab_report = ab_runner.run(
        docs,
        dataset,
        variants=[
            AblationVariant("g", "v1", "baseline", {}),
            AblationVariant("g", "v2", "hybrid", {}),
        ],
    )
    assert ui_charts.ablation_delta_chart(ab_report.to_dataframe()).to_dict()["mark"]

    gen_rep = GenerationBenchmarkReport(
        run_id="gen_eval_test",
        timestamp_utc="20261228T000000Z",
        config_name="hybrid_rerank",
        strategy_label="D. Hybrid + Cross-Encoder Rerank",
        dataset_name="test",
        dataset_version="2.0.0",
        subset_size=10,
        corpus_hash="abc",
        llm_model="gemini-2.5-flash",
        generation_mode="gemini",
        confidence_gating_enabled=True,
        pipeline_settings={},
        retrieval_metrics={"recall@5": 0.9},
        generation_metrics={
            "faithfulness": 0.9,
            "answer_relevancy": 0.85,
            "context_precision": 0.8,
            "context_recall": 0.9,
            "answer_correctness": 0.87,
        },
        abstention_metrics={
            "abstention_precision": 0.8,
            "abstention_recall": 0.9,
            "false_answer_rate": 0.1,
            "hallucination_rate": 0.05,
        },
        operational_metrics={},
    )
    assert ui_charts.generation_metrics_chart([gen_rep]).to_dict()["mark"]
    assert ui_charts.abstention_hallucination_chart([gen_rep]).to_dict()["mark"]

    highlighted = ui_app.highlight_evidence_html("<script>alert(1)</script> ERR-409-DIM occurred.", ["ERR-409-DIM"])
    assert "&lt;script&gt;" in highlighted
    assert "<mark" in highlighted and "ERR-409-DIM</mark>" in highlighted
    assert callable(ui_app.main)


def test_cli_main_and_ablation_generate_reports(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    class _PatchedRunner(ExperimentRunner):
        def __init__(self, app_config, **kwargs):
            super().__init__(
                app_config=app_config,
                embedder=_SmokeEmbedder(),
                reranker=_SmokeReranker(),
                in_memory_store=True,
            )

    class _PatchedAblationRunner(AblationRunner):
        def __init__(self, app_config, **kwargs):
            super().__init__(
                app_config=app_config,
                embedder=_SmokeEmbedder(),
                reranker=_SmokeReranker(),
                in_memory_store=True,
            )

    monkeypatch.setattr(cli, "ExperimentRunner", _PatchedRunner)
    monkeypatch.setattr(cli, "AblationRunner", _PatchedAblationRunner)

    exit_code = cli.main(
        [
            "--corpus",
            str(CORPUS_DIR),
            "--dataset",
            str(DATASET_PATH),
            "--strategies",
            "baseline",
            "hybrid",
            "--gate-strategy",
            "hybrid",
            "--output-dir",
            str(tmp_path),
        ]
    )
    assert exit_code == 0
    assert (tmp_path / "latest_comparison.csv").exists()
    assert (tmp_path / "latest_report.md").exists()
    assert (tmp_path / "latest_gate_report.json").exists()

    ab_exit = cli.main(
        [
            "--corpus",
            str(CORPUS_DIR),
            "--dataset",
            str(DATASET_PATH),
            "--ablation",
            "--ablation-groups",
            "retrieval_method",
            "--output-dir",
            str(tmp_path),
        ]
    )
    assert ab_exit == 0
    assert list(tmp_path.glob("ablation_*.csv"))
