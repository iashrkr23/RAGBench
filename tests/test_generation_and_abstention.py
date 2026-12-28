"""Unit and integration tests for generation evaluation, RAGAS scoring, and abstention gating."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ragbench.core.config import AppConfig
from ragbench.core.models import Chunk, RetrievedChunk
from ragbench.evaluation import (
    GenerationEvaluationRunner,
    evaluate_abstention_and_hallucination,
    evaluate_generation_with_ragas,
    load_benchmark_dataset,
    load_generation_reports,
    select_representative_subset,
)
from ragbench.generation import GenerationResult, build_citations
from ragbench.ingestion import DocumentLoader
from ragbench.pipeline import PipelineSettings, RAGPipeline, assess_retrieval_confidence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CORPUS_DIR = PROJECT_ROOT / "benchmarks" / "corpus"
DATASET_V2_PATH = PROJECT_ROOT / "benchmarks" / "datasets" / "ragbench_benchmark_v2.json"


class _StubEmbedder:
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


class _StubReranker:
    def rerank(self, query: str, candidates: list[RetrievedChunk], top_k: int = 5) -> list[RetrievedChunk]:
        q_tokens = set(query.lower().split())
        out = []
        for idx, rc in enumerate(candidates[:top_k], start=1):
            overlap = len(q_tokens & set(rc.chunk.text.lower().split()))
            score = 3.0 if overlap >= 2 else -4.5
            out.append(
                RetrievedChunk(
                    chunk=rc.chunk,
                    score=score,
                    rank=idx,
                    retriever="cross_encoder",
                    component_scores={"rerank": score},
                )
            )
        return out


class _StubLLMGenerator:
    has_api_key = True
    model_name = "gemini-2.5-flash"

    def generate(self, query: str, retrieved_chunks: list[RetrievedChunk], allow_offline_fallback: bool = True) -> GenerationResult:
        citations = build_citations(retrieved_chunks)
        if "err-409" in query.lower() or "heliosdb" in query.lower():
            ans = "HeliosDB supports consistent hashing and ERR-409-DIM checks [01_heliosdb_architecture.md p.1]."
        else:
            ans = "Based on the system docs, the requested setting is 42."  # intentionally false on unanswerable when ungated
        return GenerationResult(
            answer=ans,
            citations=citations,
            prompt_tokens=120,
            completion_tokens=24,
            total_tokens=144,
            estimated_cost_usd=0.000032,
            latency_ms=15.0,
            model_name=self.model_name,
            generation_mode="gemini",
        )


def test_select_representative_subset_preserves_all_categories() -> None:
    ds = load_benchmark_dataset(DATASET_V2_PATH)
    sub = select_representative_subset(ds, max_questions=28, seed=42)
    assert len(sub.questions) == 28
    assert sub.dataset_version == ds.dataset_version
    cats = sub.category_counts()
    for cat in ds.category_counts():
        assert cats.get(cat, 0) >= 2


def test_ragas_never_fabricates_without_key_and_scores_with_injected_scorer() -> None:
    skipped = evaluate_generation_with_ragas(
        samples=[{"user_input": "q", "response": "a", "retrieved_contexts": ["c"], "reference": "r"}],
        unanswerable_answers=["I cannot answer this based on the provided documents."],
        api_key=None,
    )
    assert skipped.evaluator_backend == "skipped_no_api_key"
    assert skipped.faithfulness is None
    assert skipped.answer_correctness is None
    assert skipped.unanswerable_abstention_rate == pytest.approx(1.0)

    def _fake_scorer(samples):
        return [
            {
                "faithfulness": 0.9,
                "answer_relevancy": 0.85,
                "context_precision": 0.8,
                "context_recall": 0.95,
                "answer_correctness": 0.88,
            }
            for _ in samples
        ]

    scored = evaluate_generation_with_ragas(
        samples=[{"user_input": "q", "response": "a", "retrieved_contexts": ["c"], "reference": "r"}],
        unanswerable_answers=["I cannot answer this."],
        api_key="dummy-for-injected-scorer",
        scorer_fn=_fake_scorer,
    )
    assert scored.evaluator_backend == "ragas_injected"
    assert scored.faithfulness == pytest.approx(0.9)
    assert scored.answer_correctness == pytest.approx(0.88)


def test_abstention_and_hallucination_metrics() -> None:
    records = [
        {"category": "unanswerable", "generated_answer": "I cannot answer this based on the provided documents.", "faithfulness": None},
        {"category": "unanswerable", "generated_answer": "It costs $99 per month.", "faithfulness": None},
        {"category": "direct_factual", "generated_answer": "HeliosDB uses consistent hashing.", "faithfulness": 0.95},
        {"category": "direct_factual", "generated_answer": "I cannot answer this based on the provided documents.", "faithfulness": None},
        {"category": "partially_answerable", "generated_answer": "Growth costs $0.40, however BM25-only pricing is not specified.", "faithfulness": 0.80},
    ]
    metrics, annotated = evaluate_abstention_and_hallucination(records, faithfulness_threshold=0.5)
    assert metrics.abstention_tp == 1
    assert metrics.abstention_fn == 1
    assert metrics.abstention_fp == 1
    assert metrics.abstention_precision == pytest.approx(0.5)
    assert metrics.abstention_recall == pytest.approx(0.5)
    assert metrics.false_answer_rate == pytest.approx(0.5)
    assert metrics.partial_acknowledgment_rate == pytest.approx(1.0)
    assert metrics.hallucination_rate == pytest.approx(0.2)
    assert annotated[1]["false_answer"] is True
    assert annotated[3]["false_abstention"] is True


def test_confidence_gating_refuses_unsupported_queries() -> None:
    settings = PipelineSettings(
        strategy="hybrid_rerank",
        enable_confidence_gating=True,
        min_rerank_score=-1.0,
        min_query_term_overlap=0.25,
    )
    low_chunk = RetrievedChunk(
        Chunk("c1", "d1", "f.txt", 1, 0, "Unrelated storage info.", 0, 23, "fixed"),
        score=-4.5,
        rank=1,
        retriever="cross_encoder",
    )
    ok, conf, reason = assess_retrieval_confidence("What is DiskANN pricing?", [low_chunk], settings)
    assert ok is False
    assert 0.0 <= conf <= 1.0
    assert "rerank_score" in reason


def test_generation_evaluation_runner_end_to_end(tmp_path: Path) -> None:
    docs = DocumentLoader().load_directory(CORPUS_DIR)
    ds = load_benchmark_dataset(DATASET_V2_PATH)
    cfg = AppConfig()
    cfg.generation.api_key = "test-key"

    def _fake_ragas(samples):
        return [
            {
                "faithfulness": 0.92,
                "answer_relevancy": 0.88,
                "context_precision": 0.84,
                "context_recall": 0.90,
                "answer_correctness": 0.86,
            }
            for _ in samples
        ]

    runner = GenerationEvaluationRunner(
        app_config=cfg,
        embedder=_StubEmbedder(),
        reranker=_StubReranker(),
        generator=_StubLLMGenerator(),
        ragas_scorer=_fake_ragas,
        in_memory_store=True,
    )
    rep = runner.run(
        strategy="hybrid_rerank",
        documents=docs,
        dataset=ds,
        subset_size=14,
        settings_overrides={"enable_confidence_gating": True, "min_rerank_score": -1.0, "min_query_term_overlap": 0.35},
        run_ragas=True,
        output_dir=tmp_path,
    )
    assert rep.subset_size == 14
    assert rep.generation_metrics["answer_correctness"] == pytest.approx(0.86)
    assert rep.abstention_metrics["unanswerable_count"] >= 2
    assert rep.operational_metrics["total_tokens"] >= 0

    loaded = load_generation_reports(tmp_path)
    assert len(loaded) == 1
    assert len(loaded[0].samples_dataframe()) == 14
