"""Altair chart builders for the RAGBench Streamlit dashboard."""

from __future__ import annotations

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
