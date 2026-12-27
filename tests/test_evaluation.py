"""Unit and integration tests for benchmark dataset integrity, metrics, runner, and quality gates."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ragbench.core.config import AppConfig, EvaluationThresholds
from ragbench.core.models import Chunk, RetrievedChunk
from ragbench.evaluation import (
    EvidenceReference,
    ExperimentRunner,
    check_quality_gates,
    chunk_matches_evidence,
    evaluate_retrieval_for_query,
    load_benchmark_dataset,
    load_experiment_history,
    summary_dataframe,
)
from ragbench.ingestion import DocumentLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CORPUS_DIR = PROJECT_ROOT / "benchmarks" / "corpus"
DATASET_V1_PATH = PROJECT_ROOT / "benchmarks" / "datasets" / "ragbench_benchmark_v1.json"
DATASET_V2_PATH = PROJECT_ROOT / "benchmarks" / "datasets" / "ragbench_benchmark_v2.json"
DATASET_PATH = DATASET_V1_PATH


class _HashTestEmbedder:
    """Fast deterministic n-gram hashing embedder for offline evaluation runner tests."""

    def __init__(self, dim: int = 128) -> None:
        self.dim = dim

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        rows = []
        for text in texts:
            vec = np.zeros(self.dim, dtype=np.float32)
            lower = text.lower()
            for token in lower.split():
                idx = hash(token) % self.dim
                vec[idx] += 1.0
            norm = float(np.linalg.norm(vec))
            rows.append(vec / norm if norm > 0 else vec)
        return np.vstack(rows)

    def embed_query(self, query: str) -> np.ndarray:
        return self.embed_texts([query])[0]


class _LexicalOverlapReranker:
    """Lightweight test reranker scoring token overlap."""

    def rerank(
        self, query: str, candidates: list[RetrievedChunk], top_k: int = 5
    ) -> list[RetrievedChunk]:
        q_tokens = set(query.lower().split())
        scored = sorted(
            candidates,
            key=lambda rc: (
                -len(q_tokens & set(rc.chunk.text.lower().split())),
                rc.rank,
            ),
        )
        out: list[RetrievedChunk] = []
        for rank_idx, rc in enumerate(scored[:top_k], start=1):
            out.append(
                RetrievedChunk(
                    chunk=rc.chunk,
                    score=float(len(q_tokens & set(rc.chunk.text.lower().split()))),
                    rank=rank_idx,
                    retriever="cross_encoder",
                    component_scores={**rc.component_scores, "pre_rerank_rank": float(rc.rank)},
                )
            )
        return out


def test_benchmark_dataset_structure_and_corpus_ground_truth_integrity() -> None:
    """Verify v1 (55Q) and v2 (>=150Q) datasets and confirm every evidence span exists."""
    docs = DocumentLoader().load_directory(CORPUS_DIR)
    assert len(docs) == 12
    page_lookup = {
        (doc.filename, page.page_number): page.text
        for doc in docs
        for page in doc.pages
    }

    for ds_path, min_q, expected_cats in (
        (
            DATASET_V1_PATH,
            50,
            ("direct_factual", "semantic_paraphrase", "multi_document", "numerical_date", "unanswerable"),
        ),
        (
            DATASET_V2_PATH,
            150,
            (
                "direct_factual",
                "semantic_paraphrase",
                "multi_document",
                "numerical_date",
                "partially_answerable",
                "ambiguous",
                "unanswerable",
            ),
        ),
    ):
        dataset = load_benchmark_dataset(ds_path)
        assert len(dataset.questions) >= min_q
        counts = dataset.category_counts()
        for cat in expected_cats:
            assert counts.get(cat, 0) >= 5, f"{ds_path.name}: insufficient '{cat}'"

        for q in dataset.answerable_questions:
            for ref in q.relevant_sources:
                key = (ref.filename, ref.page_number or 1)
                assert key in page_lookup, f"{q.question_id}: missing {key} in corpus"
                dummy_chunk = Chunk(
                    chunk_id="check",
                    doc_id="check",
                    filename=ref.filename,
                    page_number=ref.page_number or 1,
                    chunk_index=0,
                    text=page_lookup[key],
                    char_start=0,
                    char_end=len(page_lookup[key]),
                    strategy="fixed",
                )
                assert chunk_matches_evidence(
                    dummy_chunk, ref
                ), f"{ds_path.name} {q.question_id}: evidence '{ref.evidence}' not found in {key}"


def test_retrieval_metrics_precision_recall_mrr_ndcg() -> None:
    c1 = Chunk("c1", "d1", "doc1.md", 1, 0, "Irrelevant filler text.", 0, 20, "fixed")
    c2 = Chunk("c2", "d1", "doc1.md", 1, 1, "HeliosDB uses consistent hashing.", 21, 55, "fixed")
    c3 = Chunk("c3", "d2", "doc2.txt", 1, 0, "ERR-409-DIM triggers on mismatch.", 0, 35, "fixed")
    retrieved = [
        RetrievedChunk(c1, 0.9, 1, "dense"),
        RetrievedChunk(c2, 0.8, 2, "dense"),
        RetrievedChunk(c3, 0.7, 3, "dense"),
    ]
    refs = [
        EvidenceReference(filename="doc1.md", page_number=1, evidence="consistent hashing"),
        EvidenceReference(filename="doc2.txt", page_number=1, evidence="ERR-409-DIM"),
    ]
    m = evaluate_retrieval_for_query(retrieved, refs, k_values=(1, 3, 5))
    assert m["mrr"] == pytest.approx(0.5)
    assert m["recall@1"] == pytest.approx(0.0)
    assert m["recall@3"] == pytest.approx(1.0)
    assert m["precision@3"] == pytest.approx(2.0 / 3.0)
    assert 0.5 < m["ndcg@3"] < 1.0


def test_experiment_runner_and_quality_gates(tmp_path: Path) -> None:
    docs = DocumentLoader().load_directory(CORPUS_DIR)
    dataset = load_benchmark_dataset(DATASET_PATH)
    config = AppConfig()
    runner = ExperimentRunner(
        app_config=config,
        embedder=_HashTestEmbedder(),
        reranker=_LexicalOverlapReranker(),
        in_memory_store=True,
    )

    results = runner.run_all(
        documents=docs,
        dataset=dataset,
        strategies=("baseline", "hybrid", "hybrid_rerank"),
        run_generation=False,
        results_dir=tmp_path,
    )
    assert len(results) == 3

    loaded = load_experiment_history(tmp_path)
    assert len(loaded) == 3
    df = summary_dataframe(loaded)
    assert len(df) == 3
    assert "recall@5" in df.columns

    # Threshold failure check
    strict_gate = check_quality_gates(
        results[0],
        EvaluationThresholds(min_recall_at_5=0.99, min_precision_at_5=0.99, min_mrr=0.99, min_ndcg_at_5=0.99),
    )
    assert not strict_gate.passed
    assert strict_gate.threshold_violations

    # Regression detection check
    regressed_report = check_quality_gates(
        results[0],
        EvaluationThresholds(min_recall_at_5=0.0, min_precision_at_5=0.0, min_mrr=0.0, min_ndcg_at_5=0.0),
        baseline_result=results[0],
        max_regression_drop=0.05,
    )
    assert regressed_report.passed
