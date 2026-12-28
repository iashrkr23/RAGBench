"""Command-line interface for RAGBench retrieval, generation, contextual validation, and BEIR."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ragbench.core import load_config, setup_logging
from ragbench.evaluation import (
    ABLATION_GROUPS,
    ALL_STRATEGIES,
    EXTENDED_STRATEGIES,
    AblationRunner,
    BeirBenchmarkRunner,
    ExperimentRunner,
    GenerationEvaluationRunner,
    check_quality_gates,
    load_beir_dataset,
    load_benchmark_dataset,
    load_experiment_history,
    summary_dataframe,
    validate_contextual_retrieval,
)
from ragbench.ingestion import DocumentLoader
from ragbench.pipeline import StrategyName


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="ragbench",
        description="Run RAGBench retrieval, generation, contextual validation, ablation, and BEIR benchmarks.",
    )
    parser.add_argument("--config", type=Path, default=None, help="Path to YAML config.")
    parser.add_argument("--corpus", type=Path, default=Path("benchmarks/corpus"))
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("benchmarks/datasets/ragbench_benchmark_v1.json"),
    )
    parser.add_argument(
        "--strategies",
        nargs="+",
        choices=list(EXTENDED_STRATEGIES),
        default=list(ALL_STRATEGIES),
    )
    parser.add_argument(
        "--gate-strategy",
        choices=list(EXTENDED_STRATEGIES),
        default="hybrid_rerank",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("benchmarks/results"))
    parser.add_argument("--baseline-json", type=Path, default=None)
    parser.add_argument("--max-regression-drop", type=float, default=0.03)
    parser.add_argument("--run-generation", action="store_true")
    parser.add_argument("--run-ragas", action="store_true")
    parser.add_argument("--enforce-gates", action="store_true")
    parser.add_argument("--use-hyde", action="store_true")
    parser.add_argument("--use-multi-query", action="store_true")
    parser.add_argument("--use-contextual", action="store_true")
    parser.add_argument("--confidence-gating", action="store_true")

    # Dedicated modes
    parser.add_argument("--ablation", action="store_true")
    parser.add_argument(
        "--ablation-groups",
        nargs="+",
        choices=list(ABLATION_GROUPS),
        default=list(ABLATION_GROUPS),
    )
    parser.add_argument(
        "--generation-eval",
        action="store_true",
        help="Run dedicated end-to-end generation, RAGAS, and abstention evaluation.",
    )
    parser.add_argument("--subset-size", type=int, default=35)
    parser.add_argument(
        "--validate-contextual",
        action="store_true",
        help="Run controlled Standard vs Contextual validation separating indexing, cold, and warm latency.",
    )
    parser.add_argument(
        "--beir-dir",
        type=Path,
        default=None,
        help="Path to an extracted BEIR dataset directory (e.g. benchmarks/external/scifact).",
    )
    parser.add_argument("--beir-split", type=str, default="test")
    parser.add_argument("--beir-max-queries", type=int, default=None)
    parser.add_argument("--beir-max-docs", type=int, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    config = load_config(config_path=args.config)
    setup_logging(level=config.log_level)

    # 1. External BEIR Benchmark Mode (kept strictly separate in output_dir/external)
    if args.beir_dir is not None:
        beir_docs, beir_ds = load_beir_dataset(
            args.beir_dir,
            split=args.beir_split,
            max_queries=args.beir_max_queries,
            max_corpus_docs=args.beir_max_docs,
        )
        beir_runner = BeirBenchmarkRunner(app_config=config, in_memory_store=True)
        external_dir = args.output_dir / "external"
        print(f"\n=== External BEIR Benchmark: {beir_ds.dataset_name} ({beir_ds.split}) ===")
        for strat in args.strategies:
            res = beir_runner.run(
                strategy=strat,
                documents=beir_docs,
                beir_dataset=beir_ds,
                output_dir=external_dir,
            )
            print(
                f"{strat:16s} | NDCG@10={res.metrics.get('ndcg@10', 0.0):.4f} "
                f"| Recall@10={res.metrics.get('recall@10', 0.0):.4f} "
                f"| MRR@10={res.metrics.get('mrr@10', 0.0):.4f} "
                f"| P50={res.operational_metrics.get('p50_total_latency_ms', 0.0):.2f} ms"
            )
        return 0

    docs = DocumentLoader().load_directory(args.corpus)
    dataset = load_benchmark_dataset(args.dataset)

    # 2. Controlled Contextual Retrieval Validation
    if args.validate_contextual:
        report = validate_contextual_retrieval(
            app_config=config,
            documents=docs,
            dataset=dataset,
            output_dir=args.output_dir,
        )
        print("\n=== Controlled Contextual Retrieval Validation ===")
        print(report.to_dataframe().to_string(index=False))
        for p in report.paired_comparisons:
            print(
                f"\nPair [{p.pair_name}]: dNDCG@5={p.delta_ndcg_at_5:+.4f}, "
                f"dRecall@5={p.delta_recall_at_5:+.4f}, dMRR={p.delta_mrr:+.4f}, "
                f"index_overhead={p.indexing_overhead_ms:+.1f}ms, "
                f"wins={p.ndcg5_improved_count}, ties={p.ndcg5_tied_count}, losses={p.ndcg5_regressed_count}"
            )
        return 0

    # 3. Dedicated Generation & Abstention Evaluation
    if args.generation_eval:
        gen_runner = GenerationEvaluationRunner(app_config=config, in_memory_store=True)
        print(f"\n=== End-to-End Generation & Abstention Evaluation (subset={args.subset_size}) ===")
        for strat in args.strategies:
            rep = gen_runner.run(
                strategy=strat,
                documents=docs,
                dataset=dataset,
                subset_size=args.subset_size,
                settings_overrides={"enable_confidence_gating": args.confidence_gating},
                run_ragas=args.run_ragas or bool(config.generation.api_key),
                output_dir=args.output_dir,
            )
            print(
                f"{strat:16s} | mode={rep.generation_mode} "
                f"| Retrieval R@5={rep.retrieval_metrics.get('recall@5', 0.0):.4f} "
                f"| RAGAS={rep.generation_metrics.get('evaluator_backend')} "
                f"| AbsRecall={rep.abstention_metrics.get('abstention_recall')} "
                f"| FalseAns={rep.abstention_metrics.get('false_answer_rate')} "
                f"| Cost=${rep.operational_metrics.get('total_estimated_cost_usd', 0.0):.5f}"
            )
        return 0

    # 4. Controlled Ablation Studies
    if args.ablation:
        ablation_runner = AblationRunner(app_config=config, in_memory_store=True)
        report = ablation_runner.run(
            documents=docs,
            dataset=dataset,
            groups=tuple(args.ablation_groups),
            output_dir=args.output_dir,
        )
        df = report.to_dataframe()
        print("\n=== RAGBench Ablation Study Results ===")
        cols = [
            c
            for c in (
                "study_group",
                "variant_name",
                "precision@5",
                "recall@5",
                "mrr",
                "ndcg@5",
                "delta_ndcg@5",
                "p50_total_ms",
                "p95_total_ms",
                "p99_total_ms",
                "chunk_count",
            )
            if c in df.columns
        ]
        print(df[cols].to_string(index=False))
        return 0

    # 5. Standard Controlled Retrieval Benchmark & Quality Gate
    runner = ExperimentRunner(app_config=config, in_memory_store=True)
    strategies: tuple[StrategyName, ...] = tuple(args.strategies)
    overrides = {
        "use_hyde": args.use_hyde,
        "use_multi_query": args.use_multi_query,
        "use_contextual_chunks": args.use_contextual,
        "enable_confidence_gating": args.confidence_gating,
    }
    results = runner.run_all(
        documents=docs,
        dataset=dataset,
        strategies=strategies,
        settings_overrides=overrides,
        run_generation=args.run_generation,
        run_ragas=args.run_ragas,
        results_dir=args.output_dir,
    )

    df = summary_dataframe(results)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output_dir / "latest_comparison.csv", index=False)

    print("\n=== RAGBench Benchmark Comparison ===")
    display_cols = [
        c
        for c in (
            "config_name",
            "precision@5",
            "recall@5",
            "mrr",
            "ndcg@5",
            "p50_total_ms",
            "p95_total_ms",
            "p99_total_ms",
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

    (args.output_dir / "latest_report.md").write_text(
        gate_report.to_markdown(), encoding="utf-8"
    )
    (args.output_dir / "latest_gate_report.json").write_text(
        json.dumps(gate_report.to_dict(), indent=2), encoding="utf-8"
    )

    print("\n" + gate_report.to_markdown())

    if args.enforce_gates and not gate_report.passed:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
