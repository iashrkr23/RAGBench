"""Tests for Contextual Retrieval validation (raw_text integrity) and BEIR adapter."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from ragbench.core.config import AppConfig
from ragbench.core.models import Chunk, RetrievedChunk
from ragbench.evaluation import (
    BeirBenchmarkRunner,
    EvidenceReference,
    beir_summary_dataframe,
    chunk_matches_evidence,
    evaluate_beir_ranking,
    load_beir_dataset,
    load_benchmark_dataset,
    load_external_beir_results,
    validate_contextual_retrieval,
)
from ragbench.ingestion import DocumentLoader
from ragbench.retrieval import ContextualChunkEnricher

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CORPUS_DIR = PROJECT_ROOT / "benchmarks" / "corpus"
DATASET_V1_PATH = PROJECT_ROOT / "benchmarks" / "datasets" / "ragbench_benchmark_v1.json"


class _MiniEmbedder:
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


class _MiniReranker:
    def rerank(self, query: str, candidates: list[RetrievedChunk], top_k: int = 5) -> list[RetrievedChunk]:
        return candidates[:top_k]


def test_chunk_matches_evidence_ignores_synthetic_context_header() -> None:
    from ragbench.core.models import Document, DocumentPage

    doc = Document(
        doc_id="d_inc",
        filename="03_incident_postmortems.md",
        file_type="md",
        source_path="03_incident_postmortems.md",
        content_hash="h1",
        pages=[
            DocumentPage(
                doc_id="d_inc",
                filename="03_incident_postmortems.md",
                file_type="md",
                page_number=1,
                text="# Incident INC-2025-014: EU-Central Query Latency Spike\n\nBody text.",
            )
        ],
        metadata={"title": "Incident INC-2025-014: EU-Central Query Latency Spike"},
    )
    later_chunk = Chunk(
        chunk_id="c_later",
        doc_id="d_inc",
        filename="03_incident_postmortems.md",
        page_number=1,
        chunk_index=2,
        text="Incident INC-2025-041 burst rate limiter clock drift.",
        char_start=100,
        char_end=153,
        strategy="fixed",
    )
    enriched = ContextualChunkEnricher().enrich_chunks([later_chunk], documents=[doc])[0]
    assert "Incident INC-2025-014" in enriched.text  # present in synthetic header
    ref = EvidenceReference(
        filename="03_incident_postmortems.md",
        page_number=1,
        evidence="Incident INC-2025-014: EU-Central Query Latency Spike",
    )
    # Must NOT match solely via synthetic context header!
    assert chunk_matches_evidence(enriched, ref) is False


def test_validate_contextual_retrieval_separates_indexing_cold_and_warm_latency(tmp_path: Path) -> None:
    docs = DocumentLoader().load_directory(CORPUS_DIR)
    ds = load_benchmark_dataset(DATASET_V1_PATH)
    cfg = AppConfig()
    rep = validate_contextual_retrieval(
        app_config=cfg,
        documents=docs,
        dataset=ds,
        embedder=_MiniEmbedder(),
        reranker=_MiniReranker(),
        include_rerank_pair=True,
        output_dir=tmp_path,
    )
    assert len(rep.variants) == 4
    assert len(rep.paired_comparisons) == 2
    df = rep.to_dataframe()
    assert {"indexing_ms", "cold_p50_ms", "warm_p50_ms", "warm_rerank_cache_hit"}.issubset(df.columns)
    assert (tmp_path / f"{rep.validation_id}.json").exists()


def test_beir_loader_and_isolated_benchmark_runner(tmp_path: Path) -> None:
    beir_dir = tmp_path / "mini_scifact"
    (beir_dir / "qrels").mkdir(parents=True)

    corpus_rows = [
        {"_id": "doc_1", "title": "Aspirin Study", "text": "Low-dose aspirin reduces platelet aggregation in clinical trials."},
        {"_id": "doc_2", "title": "Vitamin D", "text": "Vitamin D synthesis occurs in skin exposed to UVB radiation."},
        {"_id": "doc_3", "title": "Vector Search", "text": "HNSW graphs enable fast approximate nearest neighbor search."},
    ]
    with (beir_dir / "corpus.jsonl").open("w", encoding="utf-8") as f:
        for row in corpus_rows:
            f.write(json.dumps(row) + "\n")

    query_rows = [
        {"_id": "q1", "text": "Does aspirin inhibit platelet aggregation?"},
        {"_id": "q2", "text": "How is vitamin D synthesized in the body?"},
    ]
    with (beir_dir / "queries.jsonl").open("w", encoding="utf-8") as f:
        for row in query_rows:
            f.write(json.dumps(row) + "\n")

    (beir_dir / "qrels" / "test.tsv").write_text(
        "query-id\tcorpus-id\tscore\nq1\tdoc_1\t2\nq2\tdoc_2\t1\n",
        encoding="utf-8",
    )

    docs, beir_ds = load_beir_dataset(beir_dir, split="test")
    assert len(docs) == 3
    assert len(beir_ds.queries) == 2

    ranked_metrics = evaluate_beir_ranking(["doc_2", "doc_1"], {"doc_1": 2}, k_values=(1, 5, 10))
    assert ranked_metrics["mrr@10"] == pytest.approx(0.5)
    assert ranked_metrics["recall@1"] == pytest.approx(0.0)
    assert ranked_metrics["recall@5"] == pytest.approx(1.0)

    ext_out = tmp_path / "results" / "external"
    runner = BeirBenchmarkRunner(AppConfig(), embedder=_MiniEmbedder(), in_memory_store=True)
    res = runner.run("hybrid", docs, beir_ds, output_dir=ext_out)
    assert res.benchmark_source == "beir_external"
    assert res.metrics["recall@10"] == pytest.approx(1.0)

    loaded = load_external_beir_results(ext_out)
    assert len(loaded) == 1
    assert len(beir_summary_dataframe(loaded)) == 1
