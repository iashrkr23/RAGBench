"""Altair chart builders for the RAGBench Streamlit dashboard."""

from __future__ import annotations

from typing import Any

import altair as alt
import pandas as pd

from ragbench.evaluation import ExperimentResult


def retrieval_comparison_chart(summary_df: pd.DataFrame) -> alt.Chart:
    """Grouped bar chart comparing retrieval metrics across RAG configurations."""
    metric_cols = [
        c
        for c in ("precision@5", "recall@5", "mrr", "ndcg@5")
        if c in summary_df.columns
    ]
    melted = summary_df.melt(
        id_vars=["strategy_label"],
        value_vars=metric_cols,
        var_name="Metric",
        value_name="Score",
    )
    return (
        alt.Chart(melted)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X("Metric:N", title="Retrieval Metric"),
            y=alt.Y("Score:Q", scale=alt.Scale(domain=[0, 1.0]), title="Score"),
            color=alt.Color("strategy_label:N", title="Configuration"),
            xOffset="strategy_label:N",
            tooltip=["strategy_label:N", "Metric:N", alt.Tooltip("Score:Q", format=".4f")],
        )
        .properties(height=340, title="Retrieval Quality Across Configurations")
    )


def latency_breakdown_chart(summary_df: pd.DataFrame) -> alt.Chart:
    """Stacked bar chart comparing mean retrieval and reranking latency."""
    cols = [
        c
        for c in ("mean_retrieval_ms", "mean_rerank_ms")
        if c in summary_df.columns
    ]
    melted = summary_df.melt(
        id_vars=["strategy_label"],
        value_vars=cols,
        var_name="Stage",
        value_name="Latency (ms)",
    )
    return (
        alt.Chart(melted)
        .mark_bar()
        .encode(
            x=alt.X("strategy_label:N", title="Configuration"),
            y=alt.Y("Latency (ms):Q", title="Mean Query Latency (ms)"),
            color=alt.Color("Stage:N", title="Pipeline Stage"),
            tooltip=[
                "strategy_label:N",
                "Stage:N",
                alt.Tooltip("Latency (ms):Q", format=".2f"),
            ],
        )
        .properties(height=340, title="Retrieval & Reranking Latency Breakdown")
    )


def category_performance_chart(
    results: list[ExperimentResult],
    metric_key: str = "recall@5",
) -> alt.Chart:
    """Grouped bar chart showing per-category performance across configurations."""
    rows: list[dict] = []
    for res in results:
        for category, cat_metrics in res.category_metrics.items():
            if metric_key in cat_metrics:
                rows.append(
                    {
                        "Configuration": res.strategy_label,
                        "Category": category,
                        "Score": float(cat_metrics[metric_key]),
                    }
                )
    df = pd.DataFrame(rows)
    if df.empty:
        return alt.Chart(pd.DataFrame({"x": [], "y": []})).mark_bar()

    return (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
        .encode(
            x=alt.X("Category:N", title="Question Category"),
            y=alt.Y("Score:Q", scale=alt.Scale(domain=[0, 1.0]), title=metric_key),
            color=alt.Color("Configuration:N", title="Configuration"),
            xOffset="Configuration:N",
            tooltip=["Category:N", "Configuration:N", alt.Tooltip("Score:Q", format=".4f")],
        )
        .properties(height=340, title=f"Category Performance Comparison ({metric_key})")
    )


def history_trend_chart(history_df: pd.DataFrame) -> alt.Chart:
    """Line chart tracking retrieval metrics over chronological experiment runs."""
    cols = [c for c in ("recall@5", "mrr", "ndcg@5") if c in history_df.columns]
    if history_df.empty or not cols:
        return alt.Chart(pd.DataFrame({"x": [], "y": []})).mark_line()

    ordered = history_df.sort_values("timestamp_utc").copy()
    ordered["run_label"] = ordered["timestamp_utc"] + " | " + ordered["config_name"]
    melted = ordered.melt(
        id_vars=["run_label", "timestamp_utc", "config_name"],
        value_vars=cols,
        var_name="Metric",
        value_name="Score",
    )
    return (
        alt.Chart(melted)
        .mark_line(point=True)
        .encode(
            x=alt.X("run_label:N", sort=None, title="Experiment Run"),
            y=alt.Y("Score:Q", scale=alt.Scale(domain=[0, 1.0]), title="Score"),
            color=alt.Color("Metric:N", title="Metric"),
            tooltip=["run_label:N", "Metric:N", alt.Tooltip("Score:Q", format=".4f")],
        )
        .properties(height=320, title="Historical Evaluation Trend")
    )


def confidence_interval_chart(
    results: list[ExperimentResult],
    metric_key: str = "ndcg@5",
) -> alt.Chart:
    """Point + 95% bootstrap confidence interval error-bar chart across configurations."""
    rows: list[dict] = []
    for res in results:
        ci = res.confidence_intervals.get(metric_key)
        mean_val = res.retrieval_metrics.get(metric_key)
        if mean_val is None:
            continue
        low = float(ci.get("ci_lower", mean_val)) if ci else float(mean_val)
        high = float(ci.get("ci_upper", mean_val)) if ci else float(mean_val)
        rows.append(
            {
                "Configuration": res.run_label or res.strategy_label,
                "Mean": float(mean_val),
                "CI Lower": low,
                "CI Upper": high,
            }
        )
    df = pd.DataFrame(rows)
    if df.empty:
        return alt.Chart(pd.DataFrame({"x": [], "y": []})).mark_point()

    base = alt.Chart(df).encode(
        x=alt.X("Configuration:N", sort=None, title="Configuration"),
    )
    error_bars = base.mark_errorbar(thickness=2).encode(
        y=alt.Y("CI Lower:Q", scale=alt.Scale(domain=[0, 1.0]), title=f"{metric_key} (95% CI)"),
        y2="CI Upper:Q",
        color=alt.Color("Configuration:N", legend=None),
    )
    points = base.mark_point(filled=True, size=90).encode(
        y="Mean:Q",
        color=alt.Color("Configuration:N", legend=None),
        tooltip=[
            "Configuration:N",
            alt.Tooltip("Mean:Q", format=".4f"),
            alt.Tooltip("CI Lower:Q", format=".4f"),
            alt.Tooltip("CI Upper:Q", format=".4f"),
        ],
    )
    return (error_bars + points).properties(
        height=340,
        title=f"{metric_key.upper()} with 95% Bootstrap Confidence Intervals",
    )


def accuracy_latency_scatter_chart(
    summary_df: pd.DataFrame,
    accuracy_col: str = "ndcg@5",
    latency_col: str = "p50_total_ms",
) -> alt.Chart:
    """Scatter plot showing retrieval accuracy vs query latency trade-off."""
    if (
        summary_df.empty
        or accuracy_col not in summary_df.columns
        or latency_col not in summary_df.columns
    ):
        return alt.Chart(pd.DataFrame({"x": [], "y": []})).mark_point()

    plot_df = summary_df.dropna(subset=[accuracy_col, latency_col]).copy()
    if plot_df.empty:
        return alt.Chart(pd.DataFrame({"x": [], "y": []})).mark_point()

    points = (
        alt.Chart(plot_df)
        .mark_circle(size=160)
        .encode(
            x=alt.X(f"{latency_col}:Q", title=f"{latency_col} (ms)"),
            y=alt.Y(
                f"{accuracy_col}:Q",
                scale=alt.Scale(zero=False),
                title=accuracy_col.upper(),
            ),
            color=alt.Color("strategy_label:N", title="Configuration"),
            tooltip=[
                "strategy_label:N",
                alt.Tooltip(f"{accuracy_col}:Q", format=".4f"),
                alt.Tooltip(f"{latency_col}:Q", format=".2f"),
            ],
        )
    )
    labels = points.mark_text(align="left", dx=8, dy=-6, fontSize=11).encode(
        text="strategy_label:N"
    )
    return (points + labels).properties(
        height=340,
        title=f"Accuracy vs Latency Trade-off ({accuracy_col.upper()} vs {latency_col})",
    )


def ablation_delta_chart(
    ablation_df: pd.DataFrame,
    metric_col: str = "delta_ndcg@5",
) -> alt.Chart:
    """Bar chart showing metric deltas relative to each ablation group's baseline."""
    if ablation_df.empty or metric_col not in ablation_df.columns:
        return alt.Chart(pd.DataFrame({"x": [], "y": []})).mark_bar()

    return (
        alt.Chart(ablation_df)
        .mark_bar()
        .encode(
            y=alt.Y("variant_name:N", sort=None, title="Variant"),
            x=alt.X(f"{metric_col}:Q", title=f"Delta ({metric_col}) vs Group Baseline"),
            color=alt.Color("study_group:N", title="Study Group"),
            tooltip=[
                "study_group:N",
                "variant_name:N",
                alt.Tooltip("ndcg@5:Q", format=".4f"),
                alt.Tooltip("recall@5:Q", format=".4f"),
                alt.Tooltip("mrr:Q", format=".4f"),
                alt.Tooltip(f"{metric_col}:Q", format="+.4f"),
                alt.Tooltip("p50_total_ms:Q", format=".2f"),
            ],
        )
        .properties(height=max(280, 28 * len(ablation_df)), title=f"Ablation Impact ({metric_col})")
    )


def generation_metrics_chart(gen_reports: list[Any]) -> alt.Chart:
    """Grouped bar chart of RAGAS generation metrics across GenerationBenchmarkReports."""
    metric_keys = (
        "faithfulness",
        "answer_relevancy",
        "context_precision",
        "context_recall",
        "answer_correctness",
    )
    rows: list[dict] = []
    for rep in gen_reports:
        label = f"{rep.strategy_label} ({rep.run_id[-6:]})"
        for key in metric_keys:
            val = rep.generation_metrics.get(key)
            if val is not None:
                rows.append({"Run": label, "Metric": key, "Score": float(val)})
    df = pd.DataFrame(rows)
    if df.empty:
        return alt.Chart(pd.DataFrame({"x": [], "y": []})).mark_bar()

    return (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X("Metric:N", title="RAGAS Metric"),
            y=alt.Y("Score:Q", scale=alt.Scale(domain=[0, 1.0]), title="Score"),
            color=alt.Color("Run:N", title="Evaluation Run"),
            xOffset="Run:N",
            tooltip=["Run:N", "Metric:N", alt.Tooltip("Score:Q", format=".4f")],
        )
        .properties(height=320, title="End-to-End RAGAS Generation Quality")
    )


def abstention_hallucination_chart(gen_reports: list[Any]) -> alt.Chart:
    """Grouped bar chart for abstention precision/recall, false answer, and hallucination rates."""
    keys = (
        "abstention_precision",
        "abstention_recall",
        "false_answer_rate",
        "hallucination_rate",
        "partial_acknowledgment_rate",
    )
    rows: list[dict] = []
    for rep in gen_reports:
        label = f"{rep.strategy_label} ({rep.run_id[-6:]})"
        for key in keys:
            val = rep.abstention_metrics.get(key)
            if val is not None:
                rows.append({"Run": label, "Metric": key, "Rate": float(val)})
    df = pd.DataFrame(rows)
    if df.empty:
        return alt.Chart(pd.DataFrame({"x": [], "y": []})).mark_bar()

    return (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
        .encode(
            x=alt.X("Metric:N", title="Abstention / Safety Metric"),
            y=alt.Y("Rate:Q", scale=alt.Scale(domain=[0, 1.0]), title="Rate"),
            color=alt.Color("Run:N", title="Evaluation Run"),
            xOffset="Run:N",
            tooltip=["Run:N", "Metric:N", alt.Tooltip("Rate:Q", format=".4f")],
        )
        .properties(height=320, title="Abstention & Hallucination Analysis")
    )

