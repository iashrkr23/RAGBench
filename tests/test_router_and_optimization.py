"""Tests for AdaptiveQueryRouter, device resolution, batching, and LRU caching."""

from __future__ import annotations

import numpy as np

from ragbench.core.config import AppConfig
from ragbench.core.models import Chunk, Document, DocumentPage, RetrievedChunk
from ragbench.embeddings import SentenceTransformerEmbedder, resolve_device
from ragbench.generation import GeminiGenerator
from ragbench.pipeline import AdaptiveQueryRouter, PipelineSettings, RAGPipeline
from ragbench.reranking import CrossEncoderReranker


class _CountingFakeSTModel:
    def __init__(self) -> None:
        self.encode_calls = 0

    def encode(self, texts, **kwargs):
        self.encode_calls += 1
        return np.ones((len(texts), 8), dtype=np.float32)


class _BatchAwareFakeCrossEncoder:
    def __init__(self) -> None:
        self.calls: list[tuple[int, int]] = []

    def predict(self, pairs, batch_size: int = 32, show_progress_bar: bool = False):
        self.calls.append((len(pairs), batch_size))
        return [float(i + 1) for i in range(len(pairs))]


def test_adaptive_query_router_classifications() -> None:
    router = AdaptiveQueryRouter(default_candidate_k=20)

    d_exact = router.route("What does ERR-409-SNAPSHOT indicate?")
    assert d_exact.query_type == "exact_identifier_lookup"
    assert d_exact.selected_strategy == "hybrid"
    assert d_exact.bm25_weight > d_exact.dense_weight

    d_multi = router.route("Compare Growth Tier SLA and Enterprise Dedicated SLA credits")
    assert d_multi.query_type == "multi_hop_complex"
    assert d_multi.selected_strategy == "hybrid_rerank"
    assert d_multi.use_multi_query is True
    assert d_multi.candidate_k >= 25

    d_concept = router.route("How does HeliosDB prevent graph disconnection when filtering?")
    assert d_concept.query_type == "semantic_conceptual"
    assert d_concept.selected_strategy == "hybrid_rerank"

    d_short = router.route("What is the Tokyo region name?")
    assert d_short.query_type == "short_factual"
    assert d_short.selected_strategy == "hybrid"


def test_resolve_device_and_embedder_query_cache() -> None:
    assert resolve_device("cpu") == "cpu"
    assert resolve_device("auto") in {"cpu", "cuda", "mps"}

    fake_model = _CountingFakeSTModel()
    embedder = SentenceTransformerEmbedder(
        enable_query_cache=True,
        cache_max_size=2,
        model=fake_model,  # type: ignore[arg-type]
    )
    embedder.embed_query("alpha query")
    embedder.embed_query("alpha query")  # cache hit
    embedder.embed_query("beta query")
    embedder.embed_query("gamma query")  # evicts alpha

    stats = embedder.cache_stats()
    assert fake_model.encode_calls == 3
    assert stats["hits"] == 1
    assert stats["misses"] == 3
    assert stats["size"] == 2

    embedder.reset_cache()
    assert embedder.cache_stats()["size"] == 0


def test_cross_encoder_reranker_batching_and_cache() -> None:
    fake_ce = _BatchAwareFakeCrossEncoder()
    reranker = CrossEncoderReranker(
        batch_size=16,
        enable_cache=True,
        model=fake_ce,  # type: ignore[arg-type]
    )
    c1 = RetrievedChunk(
        Chunk("c1", "d1", "f.txt", 1, 0, "First passage", 0, 13, "fixed"),
        0.5,
        1,
        "hybrid",
    )
    c2 = RetrievedChunk(
        Chunk("c2", "d1", "f.txt", 1, 1, "Second passage", 14, 28, "fixed"),
        0.4,
        2,
        "hybrid",
    )
    out1 = reranker.rerank("test query", [c1, c2], top_k=2)
    assert len(out1) == 2
    assert fake_ce.calls == [(2, 16)]

    # Second call on identical query+candidates should hit cache completely
    out2 = reranker.rerank("test query", [c1, c2], top_k=2)
    assert len(out2) == 2
    assert len(fake_ce.calls) == 1
    assert reranker.cache_stats()["hits"] == 2

    # Bypassing cache forces model prediction
    reranker.rerank("test query", [c1, c2], top_k=2, use_cache=False)
    assert len(fake_ce.calls) == 2


def test_adaptive_router_pipeline_end_to_end() -> None:
    doc = Document(
        doc_id="d1",
        filename="01.md",
        file_type="md",
        source_path="01.md",
        content_hash="h1",
        pages=[
            DocumentPage(
                doc_id="d1",
                filename="01.md",
                file_type="md",
                page_number=1,
                text="ERR-409-DIM triggers on dimension mismatch. Compare Growth vs Enterprise SLA.",
            )
        ],
    )
    cfg = AppConfig()
    fake_ce = _BatchAwareFakeCrossEncoder()
    reranker = CrossEncoderReranker(model=fake_ce)  # type: ignore[arg-type]
    embedder = SentenceTransformerEmbedder(model=_CountingFakeSTModel())  # type: ignore[arg-type]

    settings = PipelineSettings.from_app_config("adaptive_router", cfg, top_k=2, candidate_k=5)
    pipeline = RAGPipeline(
        settings=settings,
        app_config=cfg,
        embedder=embedder,
        reranker=reranker,
        generator=GeminiGenerator(api_key=None),
        in_memory_store=True,
    )
    pipeline.index_documents([doc])

    resp_exact = pipeline.query("What does ERR-409-DIM trigger?")
    assert resp_exact.metadata["routing_decision"]["selected_strategy"] == "hybrid"
    assert resp_exact.rerank_latency_ms == 0.0

    resp_multi = pipeline.query("Compare Growth vs Enterprise SLA tiers")
    assert resp_multi.metadata["routing_decision"]["selected_strategy"] == "hybrid_rerank"
    assert resp_multi.rerank_latency_ms >= 0.0
