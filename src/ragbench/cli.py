"""Command-line interface for running RAGBench benchmarks and CI quality gates."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ragbench.core import load_config, setup_logging
from ragbench.evaluation import (
    ALL_STRATEGIES,
    ExperimentRunner,
    check_quality_gates,
    load_benchmark_dataset,
    load_experiment_history,
    summary_dataframe,
)
from ragbench.ingestion import DocumentLoader
from ragbench.pipeline import StrategyName


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="ragbench",
        description="Run RAGBench retrieval and RAG evaluation benchmarks.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to YAML config (defaults to configs/default.yaml).",
    )
    parser.add_argument(
        "--corpus",
        type=Path,
        default=Path("benchmarks/corpus"),
        help="Directory containing benchmark corpus documents.",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("benchmarks/datasets/ragbench_benchmark_v1.json"),
        help="Path to ground-truth benchmark JSON dataset.",
    )
    parser.add_argument(
        "--strategies",
        nargs="+",
        choices=list(ALL_STRATEGIES),
        default=list(ALL_STRATEGIES),
        help="RAG configurations to benchmark.",
    )
    parser.add_argument(
        "--gate-strategy",
        choices=list(ALL_STRATEGIES),
        default="hybrid_rerank",
        help="Strategy evaluated against quality gate thresholds and regressions.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("benchmarks/results"),
        help="Directory to persist JSON/CSV/Markdown reports.",
    )
    parser.add_argument(
        "--baseline-json",
        type=Path,
        default=None,
        help="Optional baseline ExperimentResult JSON for regression detection.",
    )
    parser.add_argument(
        "--max-regression-drop",
        type=float,
        default=0.03,
        help="Maximum allowed metric drop relative to baseline-json before failing.",
    )
    parser.add_argument(
        "--run-generation",
        action="store_true",
        help="Generate answers during benchmark (uses Gemini if GEMINI_API_KEY is set).",
    )
    parser.add_argument(
        "--run-ragas",
        action="store_true",
        help="Run RAGAS LLM-based generation metrics (requires GEMINI_API_KEY).",
    )
    parser.add_argument(
        "--enforce-gates",
        action="store_true",
        help="Exit with non-zero status code if quality gates or regression checks fail.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    config = load_config(config_path=args.config)
    setup_logging(level=config.log_level)

    docs = DocumentLoader().load_directory(args.corpus)
    dataset = load_benchmark_dataset(args.dataset)

    runner = ExperimentRunner(app_config=config, in_memory_store=True)
    strategies: tuple[StrategyName, ...] = tuple(args.strategies)
    results = runner.run_all(
        documents=docs,
        dataset=dataset,
        strategies=strategies,
        run_generation=args.run_generation,
        run_ragas=args.run_ragas,
        results_dir=args.output_dir,
    )

    df = summary_dataframe(results)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "latest_comparison.csv"
    df.to_csv(csv_path, index=False)

    print("\n=== RAGBench Benchmark Comparison ===")
    display_cols = [
        c
        for c in (
            "config_name",
            "precision@5",
            "recall@5",
            "mrr",
            "ndcg@5",
            "mean_retrieval_ms",
            "mean_rerank_ms",
            "chunk_count",
        )
        if c in df.columns
    ]
    print(df[display_cols].to_string(index=False))

    gate_target = next(
        (r for r in results if r.config_name == args.gate_strategy),
        results[-1],
    )

    baseline_res = None
    if args.baseline_json is not None and args.baseline_json.exists():
        from ragbench.evaluation import ExperimentResult

        baseline_res = ExperimentResult.from_dict(
            json.loads(args.baseline_json.read_text(encoding="utf-8"))
        )
    else:
        # Compare against earlier saved run of the same strategy if available
        history = [
            r
            for r in load_experiment_history(args.output_dir)
            if r.config_name == gate_target.config_name and r.run_id != gate_target.run_id
        ]
        if history:
            baseline_res = history[0]

    gate_report = check_quality_gates(
        result=gate_target,
        thresholds=config.evaluation.thresholds,
        baseline_result=baseline_res,
        max_regression_drop=args.max_regression_drop,
    )

    report_md_path = args.output_dir / "latest_report.md"
    report_json_path = args.output_dir / "latest_gate_report.json"
    report_md_path.write_text(gate_report.to_markdown(), encoding="utf-8")
    report_json_path.write_text(
        json.dumps(gate_report.to_dict(), indent=2), encoding="utf-8"
    )

    print("\n" + gate_report.to_markdown())

    if args.enforce_gates and not gate_report.passed:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
