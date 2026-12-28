"""Streamlit dashboard for RAG Playground, Experiment Lab, Ablation Studies, and Evaluation History."""

from __future__ import annotations

import html
import json
import re
from dataclasses import replace
from pathlib import Path

import pandas as pd
import streamlit as st

from ragbench.core import AppConfig, load_config, setup_logging
from ragbench.core.models import Document
from ragbench.embeddings import SentenceTransformerEmbedder
from ragbench.evaluation import (
    ABLATION_GROUPS,
    EXTENDED_STRATEGIES,
    AblationRunner,
    ExperimentResult,
    ExperimentRunner,
    GenerationEvaluationRunner,
    beir_summary_dataframe,
    check_quality_gates,
    compute_corpus_hash,
    load_benchmark_dataset,
    load_experiment_history,
    load_external_beir_results,
    load_generation_reports,
    summary_dataframe,
)
from ragbench.ingestion import DocumentLoader, DocumentValidationError
from ragbench.pipeline import STRATEGY_LABELS, PipelineSettings, RAGPipeline, StrategyName
from ragbench.reranking import CrossEncoderReranker
from ragbench.ui.charts import (
    ablation_delta_chart,
    abstention_hallucination_chart,
    accuracy_latency_scatter_chart,
    category_performance_chart,
    confidence_interval_chart,
    generation_metrics_chart,
    history_trend_chart,
    latency_breakdown_chart,
    retrieval_comparison_chart,
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CORPUS_DIR = PROJECT_ROOT / "benchmarks" / "corpus"
DATASETS_DIR = PROJECT_ROOT / "benchmarks" / "datasets"
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "benchmarks" / "results"
EXTERNAL_RESULTS_DIR = DEFAULT_RESULTS_DIR / "external"


def highlight_evidence_html(text: str, terms: list[str]) -> str:
    """Safely escape text and highlight evidence spans or query terms with <mark>."""
    escaped = html.escape(text)
    cleaned_terms = sorted(
        {t.strip() for t in terms if len(t.strip()) >= 3},
        key=len,
        reverse=True,
    )
    if not cleaned_terms:
        return escaped.replace("\n", "<br/>")

    pattern = re.compile(
        "(" + "|".join(re.escape(html.escape(t)) for t in cleaned_terms[:12]) + ")",
        flags=re.IGNORECASE,
    )
    highlighted = pattern.sub(
        r"<mark style='background-color:#fde68a;padding:0 2px;border-radius:2px;'>\1</mark>",
        escaped,
    )
    return highlighted.replace("\n", "<br/>")


@st.cache_resource(show_spinner="Loading Sentence Transformer embedding model...")
def _cached_embedder(
    model_name: str,
    batch_size: int,
    normalize: bool,
    device: str,
) -> SentenceTransformerEmbedder:
    return SentenceTransformerEmbedder(
        model_name=model_name,
        batch_size=batch_size,
        normalize_embeddings=normalize,
        device=device,
    )


@st.cache_resource(show_spinner="Loading Cross-Encoder reranker model...")
def _cached_reranker(model_name: str, batch_size: int, device: str) -> CrossEncoderReranker:
    return CrossEncoderReranker(model_name=model_name, batch_size=batch_size, device=device)


def _init_session_state() -> None:
    st.session_state.setdefault("documents", [])
    st.session_state.setdefault("playground_pipelines", {})
    st.session_state.setdefault("latest_lab_results", [])
    st.session_state.setdefault("latest_ablation_report", None)


def _available_datasets() -> list[Path]:
    files = sorted(DATASETS_DIR.glob("*.json"), reverse=True)
    return files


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
    chunk_overlap = st.sidebar.slider(
        "Chunk Overlap (chars)",
        0,
        min(400, chunk_size - 32),
        base_config.chunking.chunk_overlap,
        16,
    )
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

    st.sidebar.subheader("4. Advanced Retrieval & Perf")
    use_hyde = st.sidebar.checkbox("Enable HyDE", value=False)
    use_multi_query = st.sidebar.checkbox("Enable Multi-Query RRF", value=False)
    use_contextual = st.sidebar.checkbox("Enable Contextual Chunks", value=False)
    rerank_batch_size = st.sidebar.selectbox("Reranker Batch Size", [8, 16, 32, 64], index=2)
    enable_cache = st.sidebar.checkbox("Enable Query/Rerank LRU Cache", value=True)
    enable_gating = st.sidebar.checkbox(
        "Enable Confidence Abstention Gate",
        value=bool(base_config.abstention.enable_confidence_gating),
    )
    min_overlap = st.sidebar.slider(
        "Min Query Term Overlap (Gate)",
        0.0,
        0.8,
        float(base_config.abstention.min_query_term_overlap),
        0.05,
        disabled=not enable_gating,
    )

    overrides = {
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "semantic_similarity_threshold": sem_threshold,
        "top_k": top_k,
        "candidate_k": candidate_k,
        "dense_weight": dense_weight,
        "bm25_weight": bm25_weight if (dense_weight + bm25_weight) > 0 else 0.5,
        "rerank_top_k": top_k,
        "rerank_batch_size": rerank_batch_size,
        "use_hyde": use_hyde,
        "use_multi_query": use_multi_query,
        "use_contextual_chunks": use_contextual,
        "enable_query_cache": enable_cache,
        "enable_confidence_gating": enable_gating,
        "min_query_term_overlap": min_overlap,
    }
    return effective_config, overrides


def _render_playground(config: AppConfig, overrides: dict) -> None:
    st.header("RAG Playground")
    st.write(
        "Test RAG configurations (A–D + Adaptive Router) interactively, inspect highlighted "
        "retrieved chunks, component scores, router decisions, and latency/token telemetry."
    )

    docs: list[Document] = st.session_state["documents"]
    if not docs:
        st.info("Load the Benchmark Corpus or upload documents from the sidebar to begin.")
        return

    strategy: StrategyName = st.selectbox(
        "Select RAG Configuration",
        options=list(EXTENDED_STRATEGIES),
        format_func=lambda s: STRATEGY_LABELS[s],
    )

    settings = PipelineSettings.from_app_config(strategy, config, **overrides)
    cache_key = f"{compute_corpus_hash(docs)}_{strategy}_{settings.fingerprint()}"

    sample_queries = [
        "What causes error ERR-409 in HeliosDB?",
        "Compare the Tokyo (ap-northeast-1) launch date with its Enterprise burst QPM cap.",
        "How does HeliosDB prevent graph disconnection on narrow metadata filters?",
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
            config.embedding.device,
        )
        reranker = (
            _cached_reranker(
                config.reranking.model_name,
                overrides["rerank_batch_size"],
                config.reranking.device,
            )
            if strategy in {"hybrid_rerank", "adaptive_router"}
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

        if "routing_decision" in response.metadata:
            rd = response.metadata["routing_decision"]
            st.info(
                f"**Adaptive Router Decision:** `{rd['query_type']}` → "
                f"**{rd['selected_strategy']}** (multi_query={rd['use_multi_query']}, "
                f"hyde={rd['use_hyde']}) — {rd['reason']}"
            )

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

        query_terms = [t for t in re.findall(r"[A-Za-z0-9_-]{3,}", query_text)]
        st.subheader(f"Retrieved Chunks & Evidence Highlighting ({len(response.retrieved_chunks)})")
        for rc in response.retrieved_chunks:
            title = (
                f"Rank #{rc.rank} | {rc.chunk.filename} (p.{rc.chunk.page_number}) "
                f"| score={rc.score:.4f} | retriever={rc.retriever}"
            )
            with st.expander(title, expanded=(rc.rank == 1)):
                st.markdown(
                    highlight_evidence_html(rc.chunk.text, query_terms),
                    unsafe_allow_html=True,
                )
                st.json(
                    {
                        "chunk_id": rc.chunk.chunk_id,
                        "strategy": rc.chunk.strategy,
                        "component_scores": rc.component_scores,
                        "metadata": rc.chunk.metadata,
                    }
                )


def _render_experiment_lab(config: AppConfig, overrides: dict) -> None:
    st.header("Experiment Lab & Failure Analysis")
    st.write(
        "Run fixed configurations (A–D) and the Adaptive Retrieval Router under identical corpus, "
        "dataset, and statistical evaluation rules."
    )

    docs: list[Document] = st.session_state["documents"]
    if not docs:
        if st.button("Load Default Benchmark Corpus Now"):
            docs = DocumentLoader().load_directory(DEFAULT_CORPUS_DIR)
            st.session_state["documents"] = docs
            st.rerun()
        st.info("Load the Benchmark Corpus from the sidebar or button above to run experiments.")
        return

    ds_files = _available_datasets()
    selected_ds_path = st.selectbox(
        "Benchmark Dataset",
        options=ds_files,
        format_func=lambda p: p.name,
    )
    dataset = load_benchmark_dataset(selected_ds_path)
    st.caption(
        f"Dataset: **{dataset.dataset_name}** v{dataset.dataset_version} | "
        f"**{len(dataset.questions)}** questions ({dataset.category_counts()})"
    )

    col_opt1, col_opt2, col_opt3 = st.columns(3)
    selected_strategies = col_opt1.multiselect(
        "Configurations to Run",
        options=list(EXTENDED_STRATEGIES),
        default=list(EXTENDED_STRATEGIES),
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
            config.embedding.device,
        )
        reranker = (
            _cached_reranker(
                config.reranking.model_name,
                overrides["rerank_batch_size"],
                config.reranking.device,
            )
            if any(s in {"hybrid_rerank", "adaptive_router"} for s in selected_strategies)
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
    st.subheader("Configuration Comparison Table (Accuracy & Latency Percentiles)")
    display_cols = [
        c
        for c in (
            "strategy_label",
            "precision@5",
            "recall@5",
            "mrr",
            "ndcg@5",
            "p50_total_ms",
            "p95_total_ms",
            "p99_total_ms",
            "mean_rerank_ms",
            "chunk_count",
        )
        if c in df.columns
    ]
    st.dataframe(df[display_cols], use_container_width=True, hide_index=True)

    c1, c2 = st.columns(2)
    c1.altair_chart(retrieval_comparison_chart(df), use_container_width=True)
    c2.altair_chart(latency_breakdown_chart(df), use_container_width=True)

    c3, c4 = st.columns(2)
    ci_metric = c3.selectbox(
        "Confidence Interval Metric",
        options=["ndcg@5", "recall@5", "mrr", "precision@5"],
        index=0,
    )
    c3.altair_chart(confidence_interval_chart(results, metric_key=ci_metric), use_container_width=True)
    latency_axis = c4.selectbox(
        "Latency Percentile Axis",
        options=["p50_total_ms", "p95_total_ms", "p99_total_ms", "mean_total_ms"],
        index=0,
    )
    c4.altair_chart(
        accuracy_latency_scatter_chart(df, accuracy_col=ci_metric, latency_col=latency_axis),
        use_container_width=True,
    )

    st.subheader("Performance by Question Category")
    cat_metric = st.selectbox(
        "Category Metric",
        options=["recall@5", "mrr", "ndcg@5", "precision@5"],
        index=0,
        key="cat_metric_select",
    )
    st.altair_chart(
        category_performance_chart(results, metric_key=cat_metric),
        use_container_width=True,
    )

    st.subheader("Per-Question Failure Analysis & Evidence Highlighting")
    inspect_res = st.selectbox(
        "Select Configuration to Inspect",
        options=results,
        format_func=lambda r: f"{r.strategy_label} ({r.run_id})",
    )
    only_failures = st.checkbox("Show only suboptimal/failed queries (Recall@5 < 1.0 or MRR < 1.0)", value=True)
    q_df = inspect_res.per_question_dataframe()
    cat_filter = st.multiselect(
        "Filter Categories",
        options=sorted(q_df["category"].unique().tolist()),
        default=sorted(q_df["category"].unique().tolist()),
    )
    filtered_q_df = q_df[q_df["category"].isin(cat_filter)]
    if only_failures and "recall@5" in filtered_q_df.columns:
        filtered_q_df = filtered_q_df[
            (filtered_q_df["is_answerable"] == True)
            & ((filtered_q_df["recall@5"] < 1.0) | (filtered_q_df["mrr"] < 1.0))
        ]
    st.dataframe(filtered_q_df, use_container_width=True, hide_index=True)

    # Detailed inspector for selected question
    q_records = {
        rec["question_id"]: rec
        for rec in inspect_res.per_question_results
        if rec["question_id"] in set(filtered_q_df["question_id"].tolist())
    }
    if q_records:
        sel_qid = st.selectbox("Inspect Question Evidence & Chunks", options=list(q_records.keys()))
        rec = q_records[sel_qid]
        st.markdown(f"**Question ({rec['category']} | {rec.get('difficulty', 'medium')}):** {rec['question']}")
        if rec.get("hard_negative_trap"):
            st.caption(f"Hard-Negative Trap: {rec['hard_negative_trap']}")
        st.markdown(f"**Expected Answer:** {rec['expected_answer']}")
        expected_terms = [src["evidence"] for src in rec.get("expected_sources", [])]
        if rec.get("expected_sources"):
            st.write("Expected Evidence References:", rec["expected_sources"])
        for src in rec.get("retrieved_sources", []):
            with st.expander(
                f"Rank #{src['rank']} | {src['filename']} p.{src['page_number']} | score={src['score']:.4f} ({src['retriever']})",
                expanded=(src["rank"] <= 2),
            ):
                st.markdown(
                    highlight_evidence_html(src.get("excerpt", ""), expected_terms),
                    unsafe_allow_html=True,
                )


def _render_ablation_tab(config: AppConfig) -> None:
    st.header("Controlled Ablation Studies")
    st.write(
        "Isolate single architectural factors (Dense vs Hybrid, Reranking, Fixed vs Semantic chunking, "
        "chunk sizes, Top-K/Candidate-K, Advanced Retrieval, and Batch/Caching) on the same benchmark."
    )

    docs: list[Document] = st.session_state["documents"]
    if not docs:
        if st.button("Load Benchmark Corpus for Ablation"):
            docs = DocumentLoader().load_directory(DEFAULT_CORPUS_DIR)
            st.session_state["documents"] = docs
            st.rerun()
        st.info("Load the Benchmark Corpus first to run controlled ablation studies.")
        return

    ds_files = _available_datasets()
    selected_ds_path = st.selectbox(
        "Ablation Dataset",
        options=ds_files,
        format_func=lambda p: p.name,
        key="ablation_ds_select",
    )
    selected_groups = st.multiselect(
        "Ablation Study Groups",
        options=list(ABLATION_GROUPS),
        default=["retrieval_method", "reranking_impact", "chunking_strategy"],
    )

    if st.button("Run Ablation Study", type="primary", disabled=not selected_groups):
        dataset = load_benchmark_dataset(selected_ds_path)
        embedder = _cached_embedder(
            config.embedding.model_name,
            config.embedding.batch_size,
            config.embedding.normalize_embeddings,
            config.embedding.device,
        )
        reranker = _cached_reranker(
            config.reranking.model_name,
            config.reranking.batch_size,
            config.reranking.device,
        )
        ablation_runner = AblationRunner(
            app_config=config,
            embedder=embedder,
            reranker=reranker,
            in_memory_store=True,
        )
        with st.spinner("Running controlled ablation study..."):
            report = ablation_runner.run(
                documents=docs,
                dataset=dataset,
                groups=tuple(selected_groups),
                output_dir=DEFAULT_RESULTS_DIR,
            )
        st.session_state["latest_ablation_report"] = report
        st.success(f"Ablation study `{report.study_id}` completed and saved.")

    report = st.session_state["latest_ablation_report"]
    if report is None:
        return

    ab_df = report.to_dataframe()
    st.dataframe(ab_df, use_container_width=True, hide_index=True)
    delta_col = st.selectbox(
        "Delta Metric",
        options=["delta_ndcg@5", "delta_recall@5", "delta_mrr"],
        index=0,
    )
    st.altair_chart(ablation_delta_chart(ab_df, metric_col=delta_col), use_container_width=True)

    c1, c2 = st.columns(2)
    c1.download_button(
        "Download Ablation Report (CSV)",
        data=ab_df.to_csv(index=False),
        file_name=f"{report.study_id}.csv",
        mime="text/csv",
    )
    c2.download_button(
        "Download Ablation Report (JSON)",
        data=(DEFAULT_RESULTS_DIR / f"{report.study_id}.json").read_text(encoding="utf-8")
        if (DEFAULT_RESULTS_DIR / f"{report.study_id}.json").exists()
        else ab_df.to_json(orient="records", indent=2),
        file_name=f"{report.study_id}.json",
        mime="application/json",
    )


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

    c_hist1, c_hist2 = st.columns(2)
    c_hist1.altair_chart(history_trend_chart(hist_df), use_container_width=True)
    c_hist2.altair_chart(
        accuracy_latency_scatter_chart(hist_df, accuracy_col="ndcg@5", latency_col="p50_total_ms"),
        use_container_width=True,
    )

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

    st.divider()
    st.subheader("External Benchmark Results (BEIR — Isolated from Custom Corpus)")
    beir_results = load_external_beir_results(EXTERNAL_RESULTS_DIR)
    if not beir_results:
        st.caption(
            "No external BEIR runs found in `benchmarks/results/external/`. "
            "Run `python -m ragbench.cli --beir-dir <path>` to evaluate an external BEIR dataset."
        )
    else:
        st.dataframe(beir_summary_dataframe(beir_results), use_container_width=True, hide_index=True)


def _render_generation_and_abstention_tab(config: AppConfig, overrides: dict) -> None:
    st.header("Generation, RAGAS & Abstention Evaluation")
    st.write(
        "Evaluate end-to-end answer synthesis (RAGAS Faithfulness, Answer Relevancy, Context Precision, "
        "Context Recall, Answer Correctness), abstention precision/recall, false answer rate, "
        "hallucination rate, and API cost—strictly separated from retrieval-only metrics."
    )

    docs: list[Document] = st.session_state["documents"]
    if docs:
        with st.expander("Run End-to-End Generation Evaluation on Stratified Subset", expanded=False):
            ds_files = _available_datasets()
            sel_ds = st.selectbox(
                "Dataset",
                options=ds_files,
                format_func=lambda p: p.name,
                key="gen_ds_select",
            )
            col1, col2, col3 = st.columns(3)
            sel_strat: StrategyName = col1.selectbox(
                "Configuration",
                options=list(EXTENDED_STRATEGIES),
                index=3,
                format_func=lambda s: STRATEGY_LABELS[s],
                key="gen_strat_select",
            )
            subset_n = col2.slider("Stratified Subset Size", 10, 70, 35, 5)
            run_ragas_flag = col3.checkbox(
                "Score with RAGAS (needs Gemini key)",
                value=bool(config.generation.api_key),
                disabled=not bool(config.generation.api_key),
            )
            if st.button("Run Generation & Abstention Evaluation", type="primary"):
                dataset = load_benchmark_dataset(sel_ds)
                embedder = _cached_embedder(
                    config.embedding.model_name,
                    config.embedding.batch_size,
                    config.embedding.normalize_embeddings,
                    config.embedding.device,
                )
                reranker = (
                    _cached_reranker(
                        config.reranking.model_name,
                        overrides["rerank_batch_size"],
                        config.reranking.device,
                    )
                    if sel_strat in {"hybrid_rerank", "adaptive_router"}
                    else None
                )
                runner = GenerationEvaluationRunner(
                    app_config=config,
                    embedder=embedder,
                    reranker=reranker,
                    in_memory_store=True,
                )
                with st.spinner("Generating answers and computing abstention/RAGAS metrics..."):
                    rep = runner.run(
                        strategy=sel_strat,
                        documents=docs,
                        dataset=dataset,
                        subset_size=subset_n,
                        settings_overrides=overrides,
                        run_ragas=run_ragas_flag,
                        output_dir=DEFAULT_RESULTS_DIR,
                    )
                st.success(f"Saved generation report `{rep.run_id}`.")
    else:
        st.info("Load the Benchmark Corpus from the sidebar to run new generation evaluations.")

    reports = load_generation_reports(DEFAULT_RESULTS_DIR)
    if not reports:
        st.info("No saved generation evaluation reports (`gen_eval_*.json`) found yet.")
        return

    # Accuracy, Latency, Cost Summary across runs
    summary_rows = []
    for r in reports:
        gm = r.generation_metrics
        am = r.abstention_metrics
        om = r.operational_metrics
        rm = r.retrieval_metrics
        summary_rows.append(
            {
                "run_id": r.run_id,
                "config": r.strategy_label,
                "mode": r.generation_mode,
                "gated": r.confidence_gating_enabled,
                "subset": r.subset_size,
                "ret_recall@5": rm.get("recall@5"),
                "ret_ndcg@5": rm.get("ndcg@5"),
                "faithfulness": gm.get("faithfulness"),
                "relevancy": gm.get("answer_relevancy"),
                "ctx_precision": gm.get("context_precision"),
                "ctx_recall": gm.get("context_recall"),
                "correctness": gm.get("answer_correctness"),
                "abs_precision": am.get("abstention_precision"),
                "abs_recall": am.get("abstention_recall"),
                "false_ans_rate": am.get("false_answer_rate"),
                "hallucination_rate": am.get("hallucination_rate"),
                "p50_ms": om.get("p50_total_latency_ms"),
                "tokens": om.get("total_tokens"),
                "cost_usd": om.get("total_estimated_cost_usd"),
            }
        )
    st.subheader("Accuracy, Latency & Cost Comparison (Retrieval vs Generation Separated)")
    st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

    c_g1, c_g2 = st.columns(2)
    c_g1.altair_chart(generation_metrics_chart(reports), use_container_width=True)
    c_g2.altair_chart(abstention_hallucination_chart(reports), use_container_width=True)

    selected_rep = st.selectbox(
        "Inspect Generation Report",
        options=reports,
        index=0,
        format_func=lambda r: f"{r.timestamp_utc} | {r.strategy_label} | gated={r.confidence_gating_enabled} ({r.run_id[-6:]})",
    )

    st.markdown("#### Retrieval Metrics (Separate from Generation)")
    r_cols = st.columns(4)
    for idx, k in enumerate(("precision@5", "recall@5", "mrr", "ndcg@5")):
        val = selected_rep.retrieval_metrics.get(k)
        r_cols[idx].metric(k.upper(), f"{val:.4f}" if val is not None else "N/A")

    st.markdown("#### Generation & Abstention Metrics")
    gm = selected_rep.generation_metrics
    am = selected_rep.abstention_metrics
    g_cols = st.columns(5)
    for idx, (label, key) in enumerate(
        (
            ("Faithfulness", "faithfulness"),
            ("Answer Relevancy", "answer_relevancy"),
            ("Context Precision", "context_precision"),
            ("Context Recall", "context_recall"),
            ("Answer Correctness", "answer_correctness"),
        )
    ):
        val = gm.get(key)
        g_cols[idx].metric(label, f"{val:.4f}" if val is not None else "N/A")

    a_cols = st.columns(5)
    for idx, (label, key) in enumerate(
        (
            ("Abstention Precision", "abstention_precision"),
            ("Abstention Recall", "abstention_recall"),
            ("False Answer Rate", "false_answer_rate"),
            ("Hallucination Rate", "hallucination_rate"),
            ("Partial Ack Rate", "partial_acknowledgment_rate"),
        )
    ):
        val = am.get(key)
        a_cols[idx].metric(label, f"{val:.4f}" if val is not None else "N/A")
    st.caption(
        f"RAGAS backend: `{gm.get('evaluator_backend')}` | "
        f"Hallucination method: `{am.get('hallucination_method')}`"
    )

    st.subheader("Answer-Level Failure Inspection")
    s_df = selected_rep.samples_dataframe()
    f_col1, f_col2 = st.columns(2)
    cat_sel = f_col1.multiselect(
        "Filter Categories",
        options=sorted(s_df["category"].unique().tolist()),
        default=sorted(s_df["category"].unique().tolist()),
        key="gen_cat_filter",
    )
    failure_mode = f_col2.selectbox(
        "Failure Filter",
        options=["All", "False Answers (Unanswerable)", "False Abstentions (Answerable)", "Hallucinated"],
    )
    view_df = s_df[s_df["category"].isin(cat_sel)]
    if failure_mode == "False Answers (Unanswerable)":
        view_df = view_df[view_df["false_answer"] == True]
    elif failure_mode == "False Abstentions (Answerable)":
        view_df = view_df[view_df["false_abstention"] == True]
    elif failure_mode == "Hallucinated":
        view_df = view_df[view_df["hallucinated"] == True]

    st.dataframe(view_df, use_container_width=True, hide_index=True)

    sample_map = {s["question_id"]: s for s in selected_rep.samples if s["question_id"] in set(view_df["question_id"].tolist())}
    if sample_map:
        sel_q = st.selectbox("Inspect Question Answer & Contexts", options=list(sample_map.keys()))
        s = sample_map[sel_q]
        st.markdown(f"**Question ({s['category']}):** {s['question']}")
        st.markdown(f"**Reference Answer:** {s['expected_answer']}")
        st.markdown(f"**Generated Answer (`{s['generation_mode']}`):** {s['generated_answer']}")
        st.json(
            {
                "evidence_confidence": s["evidence_confidence"],
                "abstained": s["abstained"],
                "false_answer": s["false_answer"],
                "false_abstention": s["false_abstention"],
                "hallucinated": s["hallucinated"],
                "faithfulness": s.get("faithfulness"),
                "answer_correctness": s.get("answer_correctness"),
                "tokens": s["total_tokens"],
                "cost_usd": s["estimated_cost_usd"],
            }
        )
        for idx, ctx in enumerate(s.get("retrieved_contexts", []), start=1):
            with st.expander(f"Retrieved Context #{idx}", expanded=(idx == 1)):
                st.write(ctx)

    d1, d2 = st.columns(2)
    d1.download_button(
        "Download Generation Report (JSON)",
        data=json.dumps(selected_rep.to_dict(), indent=2),
        file_name=f"{selected_rep.run_id}.json",
        mime="application/json",
    )
    d2.download_button(
        "Download Answer Samples (CSV)",
        data=s_df.to_csv(index=False),
        file_name=f"{selected_rep.run_id}_samples.csv",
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
    tab_play, tab_lab, tab_gen, tab_ablation, tab_eval = st.tabs(
        [
            "RAG Playground",
            "Experiment Lab",
            "Generation & Abstention",
            "Ablation Studies",
            "Evaluation Dashboard",
        ]
    )
    with tab_play:
        _render_playground(effective_config, overrides)
    with tab_lab:
        _render_experiment_lab(effective_config, overrides)
    with tab_gen:
        _render_generation_and_abstention_tab(effective_config, overrides)
    with tab_ablation:
        _render_ablation_tab(effective_config)
    with tab_eval:
        _render_evaluation_dashboard(effective_config)


if __name__ == "__main__":
    main()
