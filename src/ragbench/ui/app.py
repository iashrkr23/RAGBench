"""Streamlit dashboard for RAG Playground, Experiment Lab, and Evaluation History."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pandas as pd
import streamlit as st

from ragbench.core import AppConfig, load_config, setup_logging
from ragbench.core.models import Document
from ragbench.embeddings import SentenceTransformerEmbedder
from ragbench.evaluation import (
    ALL_STRATEGIES,
    ExperimentResult,
    ExperimentRunner,
    check_quality_gates,
    compute_corpus_hash,
    load_benchmark_dataset,
    load_experiment_history,
    summary_dataframe,
)
from ragbench.ingestion import DocumentLoader, DocumentValidationError
from ragbench.pipeline import STRATEGY_LABELS, PipelineSettings, RAGPipeline, StrategyName
from ragbench.reranking import CrossEncoderReranker
from ragbench.ui.charts import (
    category_performance_chart,
    history_trend_chart,
    latency_breakdown_chart,
    retrieval_comparison_chart,
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CORPUS_DIR = PROJECT_ROOT / "benchmarks" / "corpus"
DEFAULT_DATASET_PATH = PROJECT_ROOT / "benchmarks" / "datasets" / "ragbench_benchmark_v1.json"
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "benchmarks" / "results"


@st.cache_resource(show_spinner="Loading Sentence Transformer embedding model...")
def _cached_embedder(model_name: str, batch_size: int, normalize: bool) -> SentenceTransformerEmbedder:
    return SentenceTransformerEmbedder(
        model_name=model_name,
        batch_size=batch_size,
        normalize_embeddings=normalize,
    )


@st.cache_resource(show_spinner="Loading Cross-Encoder reranker model...")
def _cached_reranker(model_name: str) -> CrossEncoderReranker:
    return CrossEncoderReranker(model_name=model_name)


def _init_session_state() -> None:
    st.session_state.setdefault("documents", [])
    st.session_state.setdefault("playground_pipelines", {})
    st.session_state.setdefault("latest_lab_results", [])


def _render_sidebar(base_config: AppConfig) -> tuple[AppConfig, dict]:
    st.sidebar.title("RAGBench")
    st.sidebar.caption("RAG Evaluation & Optimization Framework")

    st.sidebar.subheader("1. Corpus Management")
    uploaded_files = st.sidebar.file_uploader(
        "Upload Documents (PDF, DOCX, TXT, MD)",
        type=["pdf", "docx", "txt", "md", "markdown"],
        accept_multiple_files=True,
    )

    col_load1, col_load2 = st.sidebar.columns(2)
    if col_load1.button("Ingest Uploads", use_container_width=True):
        if not uploaded_files:
            st.sidebar.warning("Select one or more files first.")
        else:
            loader = DocumentLoader()
            loaded_docs: list[Document] = []
            errors: list[str] = []
            for uf in uploaded_files:
                try:
                    loaded_docs.append(loader.load_bytes(uf.name, uf.getvalue()))
                except DocumentValidationError as exc:
                    errors.append(f"{uf.name}: {exc}")
            if loaded_docs:
                st.session_state["documents"] = loaded_docs
                st.session_state["playground_pipelines"] = {}
                st.sidebar.success(f"Loaded {len(loaded_docs)} uploaded document(s).")
            for err in errors:
                st.sidebar.error(err)

    if col_load2.button("Load Benchmark Corpus", use_container_width=True):
        docs = DocumentLoader().load_directory(DEFAULT_CORPUS_DIR)
        st.session_state["documents"] = docs
        st.session_state["playground_pipelines"] = {}
        st.sidebar.success(f"Loaded {len(docs)} benchmark documents.")

    active_docs: list[Document] = st.session_state["documents"]
    if active_docs:
        total_pages = sum(d.page_count for d in active_docs)
        st.sidebar.info(
            f"Active corpus: **{len(active_docs)}** docs ({total_pages} pages)"
        )
    else:
        st.sidebar.warning("No corpus loaded yet. Load the benchmark corpus or upload files.")

    st.sidebar.subheader("2. LLM Credentials (Optional)")
    api_key_input = st.sidebar.text_input(
        "Gemini API Key",
        value=base_config.generation.api_key or "",
        type="password",
        help="Defaults to GEMINI_API_KEY env var. Leave blank for offline retrieval-only / extractive mode.",
    )
    effective_gen = replace(
        base_config.generation,
        api_key=api_key_input.strip() or None,
    )
    effective_config = replace(base_config, generation=effective_gen)

    st.sidebar.subheader("3. Pipeline Hyperparameters")
    chunk_size = st.sidebar.slider("Chunk Size (chars)", 128, 1500, base_config.chunking.chunk_size, 32)
    chunk_overlap = st.sidebar.slider("Chunk Overlap (chars)", 0, min(400, chunk_size - 32), base_config.chunking.chunk_overlap, 16)
    sem_threshold = st.sidebar.slider(
        "Semantic Split Threshold",
        0.30,
        0.95,
        float(base_config.chunking.semantic_similarity_threshold),
        0.05,
    )
    top_k = st.sidebar.slider("Top-K Results", 1, 15, base_config.retrieval.top_k, 1)
    candidate_k = st.sidebar.slider(
        "Hybrid Candidate-K",
        max(top_k, 5),
        40,
        max(top_k, base_config.retrieval.candidate_k),
        1,
    )
    dense_weight = st.sidebar.slider(
        "Dense Weight (Hybrid RRF)",
        0.0,
        1.0,
        float(base_config.retrieval.dense_weight),
        0.05,
    )
    bm25_weight = round(1.0 - dense_weight, 2)
    st.sidebar.caption(f"BM25 Weight: **{bm25_weight:.2f}** | RRF k={base_config.retrieval.rrf_k}")

    overrides = {
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "semantic_similarity_threshold": sem_threshold,
        "top_k": top_k,
        "candidate_k": candidate_k,
        "dense_weight": dense_weight,
        "bm25_weight": bm25_weight if (dense_weight + bm25_weight) > 0 else 0.5,
        "rerank_top_k": top_k,
    }
    return effective_config, overrides


def _render_playground(config: AppConfig, overrides: dict) -> None:
    st.header("RAG Playground")
    st.write(
        "Test individual RAG configurations interactively against the active document corpus, "
        "inspect retrieved chunks and score breakdowns, and verify source citations."
    )

    docs: list[Document] = st.session_state["documents"]
    if not docs:
        st.info("Load the Benchmark Corpus or upload documents from the sidebar to begin.")
        return

    strategy: StrategyName = st.selectbox(
        "Select RAG Configuration",
        options=list(ALL_STRATEGIES),
        format_func=lambda s: STRATEGY_LABELS[s],
    )

    settings = PipelineSettings.from_app_config(strategy, config, **overrides)
    cache_key = f"{compute_corpus_hash(docs)}_{strategy}_{settings.fingerprint()}"

    sample_queries = [
        "What causes incident INC-2025-014 and what error code did queries return?",
        "How does HeliosDB prevent graph disconnection on narrow metadata filters?",
        "Compare Growth Tier and Enterprise Dedicated monthly uptime SLAs and credits.",
        "What is the pricing per million queries for HeliosDB v4.0 binary quantization?",
    ]
    with st.expander("Sample Questions"):
        for sq in sample_queries:
            if st.button(sq, key=f"sample_{hash(sq)}"):
                st.session_state["playground_query"] = sq

    query_text = st.text_input(
        "Ask a question about the loaded documents:",
        key="playground_query",
        placeholder="e.g. What error code triggers when mixing vector dimensions?",
    )

    if st.button("Run Query", type="primary", disabled=not query_text.strip()):
        embedder = _cached_embedder(
            config.embedding.model_name,
            config.embedding.batch_size,
            config.embedding.normalize_embeddings,
        )
        reranker = (
            _cached_reranker(config.reranking.model_name)
            if strategy == "hybrid_rerank"
            else None
        )

        pipelines: dict[str, RAGPipeline] = st.session_state["playground_pipelines"]
        if cache_key not in pipelines:
            with st.spinner(f"Indexing {len(docs)} documents for {STRATEGY_LABELS[strategy]}..."):
                pipeline = RAGPipeline(
                    settings=settings,
                    app_config=config,
                    embedder=embedder,
                    reranker=reranker,
                    in_memory_store=True,
                )
                pipeline.index_documents(docs, reset=True)
                pipelines[cache_key] = pipeline
        else:
            pipeline = pipelines[cache_key]
            pipeline.generator.api_key = config.generation.api_key

        with st.spinner("Retrieving and generating answer..."):
            response = pipeline.query(query_text.strip(), generate=True, allow_offline_fallback=True)

        st.subheader("Generated Answer")
        if response.metadata.get("generation_mode") == "extractive_offline":
            st.caption("Running in offline extractive mode (set GEMINI_API_KEY for full Gemini synthesis).")
        st.markdown(response.answer)

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Retrieval (ms)", f"{response.retrieval_latency_ms:.1f}")
        m2.metric("Rerank (ms)", f"{response.rerank_latency_ms:.1f}")
        m3.metric("Generation (ms)", f"{response.generation_latency_ms:.1f}")
        m4.metric("Total Tokens", f"{response.total_tokens}")
        m5.metric("Est. Cost (USD)", f"${response.estimated_cost_usd:.6f}")

        st.subheader(f"Retrieved Chunks & Citations ({len(response.retrieved_chunks)})")
        for rc in response.retrieved_chunks:
            title = (
                f"Rank #{rc.rank} | {rc.chunk.filename} (p.{rc.chunk.page_number}) "
                f"| score={rc.score:.4f} | retriever={rc.retriever}"
            )
            with st.expander(title, expanded=(rc.rank == 1)):
                st.write(rc.chunk.text)
                st.json(
                    {
                        "chunk_id": rc.chunk.chunk_id,
                        "strategy": rc.chunk.strategy,
                        "component_scores": rc.component_scores,
                        "metadata": rc.chunk.metadata,
                    }
                )


def _render_experiment_lab(config: AppConfig, overrides: dict) -> None:
    st.header("Experiment Lab")
    st.write(
        "Run all four configurations (A–D) under identical corpus, dataset, and evaluation rules "
        "to measure retrieval accuracy, latency trade-offs, and per-category winners."
    )

    docs: list[Document] = st.session_state["documents"]
    if not docs:
        if st.button("Load Default Benchmark Corpus Now"):
            docs = DocumentLoader().load_directory(DEFAULT_CORPUS_DIR)
            st.session_state["documents"] = docs
            st.rerun()
        st.info("Load the Benchmark Corpus from the sidebar or button above to run experiments.")
        return

    dataset = load_benchmark_dataset(DEFAULT_DATASET_PATH)
    st.caption(
        f"Dataset: **{dataset.dataset_name}** v{dataset.dataset_version} | "
        f"**{len(dataset.questions)}** questions ({dataset.category_counts()})"
    )

    col_opt1, col_opt2, col_opt3 = st.columns(3)
    selected_strategies = col_opt1.multiselect(
        "Configurations to Run",
        options=list(ALL_STRATEGIES),
        default=list(ALL_STRATEGIES),
        format_func=lambda s: STRATEGY_LABELS[s],
    )
    run_generation = col_opt2.checkbox("Enable Answer Generation", value=False)
    run_ragas = col_opt3.checkbox(
        "Run RAGAS Evaluation (needs Gemini key)",
        value=False,
        disabled=not (run_generation and bool(config.generation.api_key)),
    )

    if st.button("Run Controlled Benchmark", type="primary", disabled=not selected_strategies):
        embedder = _cached_embedder(
            config.embedding.model_name,
            config.embedding.batch_size,
            config.embedding.normalize_embeddings,
        )
        reranker = (
            _cached_reranker(config.reranking.model_name)
            if "hybrid_rerank" in selected_strategies
            else None
        )
        runner = ExperimentRunner(
            app_config=config,
            embedder=embedder,
            reranker=reranker,
            in_memory_store=True,
        )
        progress = st.progress(0.0, text="Starting controlled experiment...")
        results: list[ExperimentResult] = []
        for idx, strat in enumerate(selected_strategies):
            progress.progress(
                idx / len(selected_strategies),
                text=f"Running {STRATEGY_LABELS[strat]}...",
            )
            res = runner.run_single(
                strategy=strat,
                documents=docs,
                dataset=dataset,
                settings_overrides=overrides,
                run_generation=run_generation,
                run_ragas=run_ragas,
                results_dir=DEFAULT_RESULTS_DIR,
            )
            results.append(res)
        progress.progress(1.0, text="Experiment suite complete and saved!")
        st.session_state["latest_lab_results"] = results

    results: list[ExperimentResult] = st.session_state["latest_lab_results"]
    if not results:
        return

    df = summary_dataframe(results)
    st.subheader("Configuration Comparison Table")
    display_cols = [
        c
        for c in (
            "strategy_label",
            "precision@1",
            "precision@5",
            "recall@1",
            "recall@5",
            "mrr",
            "ndcg@5",
            "mean_retrieval_ms",
            "mean_rerank_ms",
            "chunk_count",
        )
        if c in df.columns
    ]
    st.dataframe(df[display_cols], use_container_width=True, hide_index=True)

    c1, c2 = st.columns(2)
    c1.altair_chart(retrieval_comparison_chart(df), use_container_width=True)
    c2.altair_chart(latency_breakdown_chart(df), use_container_width=True)

    st.subheader("Performance by Question Category")
    cat_metric = st.selectbox(
        "Category Metric",
        options=["recall@5", "mrr", "ndcg@5", "precision@5"],
        index=0,
    )
    st.altair_chart(
        category_performance_chart(results, metric_key=cat_metric),
        use_container_width=True,
    )

    # Category winner table
    winner_rows = []
    all_cats = sorted({cat for r in results for cat in r.category_metrics})
    for cat in all_cats:
        best_res = max(
            results,
            key=lambda r: r.category_metrics.get(cat, {}).get(cat_metric, -1.0),
        )
        winner_rows.append(
            {
                "Category": cat,
                f"Best Config ({cat_metric})": best_res.strategy_label,
                "Best Score": round(
                    best_res.category_metrics.get(cat, {}).get(cat_metric, 0.0), 4
                ),
            }
        )
    if winner_rows:
        st.dataframe(pd.DataFrame(winner_rows), use_container_width=True, hide_index=True)

    st.subheader("Per-Question Result Inspector")
    inspect_res = st.selectbox(
        "Select Configuration to Inspect",
        options=results,
        format_func=lambda r: f"{r.strategy_label} ({r.run_id})",
    )
    q_df = inspect_res.per_question_dataframe()
    cat_filter = st.multiselect(
        "Filter Categories",
        options=sorted(q_df["category"].unique().tolist()),
        default=sorted(q_df["category"].unique().tolist()),
    )
    filtered_q_df = q_df[q_df["category"].isin(cat_filter)]
    st.dataframe(filtered_q_df, use_container_width=True, hide_index=True)


def _render_evaluation_dashboard(config: AppConfig) -> None:
    st.header("Evaluation Dashboard & Regression History")
    history = load_experiment_history(DEFAULT_RESULTS_DIR)
    if not history:
        st.info(
            "No persisted experiment runs found in `benchmarks/results/`. "
            "Run an experiment in the **Experiment Lab** tab or via CLI (`ragbench`)."
        )
        return

    hist_df = summary_dataframe(history)
    st.subheader("Persisted Experiment History")
    st.dataframe(hist_df, use_container_width=True, hide_index=True)
    st.altair_chart(history_trend_chart(hist_df), use_container_width=True)

    st.subheader("Run Comparison & Regression Gate Check")
    col_a, col_b, col_tol = st.columns([2, 2, 1])
    target_run = col_a.selectbox(
        "Target Run (Current)",
        options=history,
        index=0,
        format_func=lambda r: f"{r.timestamp_utc} | {r.strategy_label} ({r.run_id[-6:]})",
    )
    baseline_options: list[ExperimentResult | None] = [None] + [
        r for r in history if r.run_id != target_run.run_id
    ]
    baseline_run = col_b.selectbox(
        "Baseline Run (Optional Comparison)",
        options=baseline_options,
        format_func=lambda r: "None (thresholds only)"
        if r is None
        else f"{r.timestamp_utc} | {r.strategy_label} ({r.run_id[-6:]})",
    )
    max_drop = col_tol.number_input("Max Regression Drop", 0.0, 0.5, 0.03, 0.01)

    gate = check_quality_gates(
        result=target_run,
        thresholds=config.evaluation.thresholds,
        baseline_result=baseline_run,
        max_regression_drop=float(max_drop),
    )

    if gate.passed:
        st.success(f"Quality Gate PASSED for `{target_run.strategy_label}`")
    else:
        st.error(f"Quality Gate FAILED for `{target_run.strategy_label}`")
        for v in gate.threshold_violations + gate.regression_violations:
            st.warning(v)

    st.markdown("#### Retrieval vs Generation Metrics")
    r_cols = st.columns(4)
    for idx, metric_name in enumerate(("precision@5", "recall@5", "mrr", "ndcg@5")):
        cur_val = target_run.retrieval_metrics.get(metric_name)
        delta_str = None
        if baseline_run and cur_val is not None:
            prev_val = baseline_run.retrieval_metrics.get(metric_name)
            if prev_val is not None:
                delta_str = f"{cur_val - prev_val:+.4f}"
        r_cols[idx].metric(
            metric_name.upper(),
            f"{cur_val:.4f}" if cur_val is not None else "N/A",
            delta=delta_str,
        )

    gm = target_run.generation_metrics
    g_cols = st.columns(5)
    for idx, (label, key) in enumerate(
        (
            ("Faithfulness", "faithfulness"),
            ("Answer Relevancy", "answer_relevancy"),
            ("Context Precision", "context_precision"),
            ("Context Recall", "context_recall"),
            ("Abstention Rate", "unanswerable_abstention_rate"),
        )
    ):
        val = gm.get(key)
        g_cols[idx].metric(label, f"{val:.4f}" if val is not None else "N/A")
    st.caption(
        f"Generation Evaluator: `{gm.get('evaluator_backend', 'unknown')}` — {gm.get('notes', '')}"
    )

    st.subheader("Export Reports")
    exp1, exp2, exp3 = st.columns(3)
    exp1.download_button(
        label="Download Run Report (JSON)",
        data=json.dumps(target_run.to_dict(), indent=2),
        file_name=f"{target_run.run_id}.json",
        mime="application/json",
    )
    exp2.download_button(
        label="Download Per-Question Details (CSV)",
        data=target_run.per_question_dataframe().to_csv(index=False),
        file_name=f"{target_run.run_id}_questions.csv",
        mime="text/csv",
    )
    exp3.download_button(
        label="Download Full History Summary (CSV)",
        data=hist_df.to_csv(index=False),
        file_name="ragbench_history_summary.csv",
        mime="text/csv",
    )


def main() -> None:
    st.set_page_config(
        page_title="RAGBench — RAG Evaluation & Optimization",
        page_icon="📊",
        layout="wide",
    )
    config = load_config()
    setup_logging(level=config.log_level)
    _init_session_state()

    effective_config, overrides = _render_sidebar(config)
    tab_play, tab_lab, tab_eval = st.tabs(
        ["RAG Playground", "Experiment Lab", "Evaluation Dashboard"]
    )
    with tab_play:
        _render_playground(effective_config, overrides)
    with tab_lab:
        _render_experiment_lab(effective_config, overrides)
    with tab_eval:
        _render_evaluation_dashboard(effective_config)


if __name__ == "__main__":
    main()
