"""Unit and integration tests for retrieval, reranking, generation, and RAG pipelines."""

from __future__ import annotations

import numpy as np
import pytest

from ragbench.core.config import AppConfig
from ragbench.core.models import Chunk, Document, DocumentPage, RetrievedChunk
from ragbench.generation import GeminiGenerator, estimate_cost_usd
from ragbench.pipeline import PipelineSettings, RAGPipeline
from ragbench.reranking import CrossEncoderReranker
from ragbench.retrieval import BM25Retriever, reciprocal_rank_fusion
from ragbench.vectorstore import ChromaVectorStore


class _DeterministicKeywordEmbedder:
    """Fast deterministic embedder encoding semantic topic clusters for unit tests."""

    _TOPICS = (
        ("vector", "chroma", "embedding", "cosine", "dense"),
        ("bm25", "lexical", "keyword", "tf-idf", "exact"),
        ("rerank", "cross-encoder", "precision", "candidate", "ms-marco"),
        ("gemini", "llm", "citation", "prompt", "token"),
    )

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        rows = []
        for text in texts:
            lower = text.lower()
            vec = [
                float(sum(1 for kw in kws if kw in lower)) + 0.05
                for kws in self._TOPICS
            ]
            arr = np.asarray(vec, dtype=np.float32)
            norm = float(np.linalg.norm(arr))
            rows.append(arr / norm if norm > 0 else arr)
        return np.vstack(rows)

    def embed_query(self, query: str) -> np.ndarray:
        return self.embed_texts([query])[0]


class _MockCrossEncoder:
    """Deterministic pair scorer boosting chunks that contain query keywords."""

    def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
        scores: list[float] = []
        for query, text in pairs:
            q_terms = set(query.lower().split())
            t_terms = set(text.lower().split())
            overlap = len(q_terms & t_terms)
            bonus = 5.0 if "ERR-409" in text and "ERR-409" in query else 0.0
            scores.append(float(overlap) + bonus)
        return scores


def _sample_corpus() -> list[Document]:
    doc1 = Document(
        doc_id="doc_arch",
        filename="rag_arch.md",
        file_type="md",
        source_path="rag_arch.md",
        content_hash="h1",
        pages=[
            DocumentPage(
                doc_id="doc_arch",
                filename="rag_arch.md",
                file_type="md",
                page_number=1,
                text=(
                    "# Dense Retrieval\n\n"
                    "ChromaDB stores dense cosine embedding vectors for semantic similarity search.\n\n"
                    "# Hybrid Search\n\n"
                    "BM25 provides exact keyword lexical matching for error codes like ERR-409 and dates."
                ),
            )
        ],
    )
    doc2 = Document(
        doc_id="doc_ops",
        filename="reranking_ops.txt",
        file_type="txt",
        source_path="reranking_ops.txt",
        content_hash="h2",
        pages=[
            DocumentPage(
                doc_id="doc_ops",
                filename="reranking_ops.txt",
                file_type="txt",
                page_number=1,
                text=(
                    "Cross-Encoder reranking scores candidate pairs jointly for high precision. "
                    "Error code ERR-409 indicates a vector index schema mismatch during upsert."
                ),
            )
        ],
    )
    return [doc1, doc2]


def _make_chunk(cid: str, text: str) -> Chunk:
    return Chunk(
        chunk_id=cid,
        doc_id="d1",
        filename="f.txt",
        page_number=1,
        chunk_index=0,
        text=text,
        char_start=0,
        char_end=len(text),
        strategy="fixed",
    )


def test_bm25_retriever_finds_exact_code() -> None:
    chunks = [
        _make_chunk("c1", "General overview of dense vector embeddings."),
        _make_chunk("c2", "Incident ERR-409 occurs when schema dimensions conflict."),
        _make_chunk("c3", "Gemini models synthesize citations from context."),
    ]
    bm25 = BM25Retriever(chunks)
    hits = bm25.retrieve("What causes ERR-409?", top_k=2)

    assert hits
    assert hits[0].chunk.chunk_id == "c2"
    assert hits[0].rank == 1
    assert hits[0].score > 0


def test_reciprocal_rank_fusion_combines_dense_and_bm25() -> None:
    c1 = RetrievedChunk(chunk=_make_chunk("c1", "alpha"), score=0.9, rank=1, retriever="dense")
    c2 = RetrievedChunk(chunk=_make_chunk("c2", "beta"), score=0.8, rank=2, retriever="dense")
    b2 = RetrievedChunk(chunk=_make_chunk("c2", "beta"), score=4.5, rank=1, retriever="bm25")
    b3 = RetrievedChunk(chunk=_make_chunk("c3", "gamma"), score=2.0, rank=2, retriever="bm25")

    fused = reciprocal_rank_fusion([c1, c2], [b2, b3], rrf_k=60, top_k=3)
    assert [r.chunk.chunk_id for r in fused] == ["c2", "c1", "c3"]
    assert fused[0].retriever == "hybrid_rrf"
    assert "dense" in fused[0].component_scores
    assert "bm25" in fused[0].component_scores


def test_cross_encoder_reranker_reorders_candidates() -> None:
    candidates = [
        RetrievedChunk(chunk=_make_chunk("c1", "Vector search overview"), score=0.9, rank=1, retriever="hybrid_rrf"),
        RetrievedChunk(chunk=_make_chunk("c2", "ERR-409 schema mismatch resolution"), score=0.5, rank=2, retriever="hybrid_rrf"),
    ]
    reranker = CrossEncoderReranker(model=_MockCrossEncoder())
    reranked = reranker.rerank("How to fix ERR-409", candidates, top_k=2)

    assert reranked[0].chunk.chunk_id == "c2"
    assert reranked[0].retriever == "cross_encoder"
    assert "pre_rerank_rank" in reranked[0].component_scores


def test_gemini_generator_offline_mode_and_pricing() -> None:
    assert estimate_cost_usd("gemini-2.5-flash", 1_000_000, 1_000_000) == pytest.approx(0.75)
    gen = GeminiGenerator(api_key=None)
    assert not gen.has_api_key

    chunk = RetrievedChunk(
        chunk=_make_chunk("c1", "ChromaDB supports cosine similarity."),
        score=0.92,
        rank=1,
        retriever="dense",
    )
    res = gen.generate("What similarity does ChromaDB support?", [chunk])
    assert res.generation_mode == "extractive_offline"
    assert "ChromaDB" in res.answer
    assert len(res.citations) == 1

    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        gen.generate("test", [chunk], allow_offline_fallback=False)


@pytest.mark.parametrize("strategy", ["baseline", "semantic", "hybrid", "hybrid_rerank"])
def test_all_four_rag_pipelines_end_to_end(strategy: str) -> None:
    docs = _sample_corpus()
    embedder = _DeterministicKeywordEmbedder()
    config = AppConfig()
    settings = PipelineSettings.from_app_config(
        strategy=strategy,  # type: ignore[arg-type]
        config=config,
        chunk_size=140,
        chunk_overlap=20,
        semantic_min_chunk_chars=30,
        semantic_max_chunk_chars=220,
        top_k=3,
        candidate_k=5,
        rerank_top_k=2,
    )
    store = ChromaVectorStore(
        collection_name=f"test_{strategy}_{settings.fingerprint()}",
        in_memory=True,
    )
    pipeline = RAGPipeline(
        settings=settings,
        app_config=config,
        embedder=embedder,
        reranker=CrossEncoderReranker(model=_MockCrossEncoder()),
        generator=GeminiGenerator(api_key=None),
        vector_store=store,
    )

    stats = pipeline.index_documents(docs)
    assert stats.document_count == 2
    assert stats.chunk_count >= 2

    response = pipeline.query("What does ERR-409 indicate?")
    assert response.config_name == strategy
    assert response.retrieved_chunks
    assert response.retrieval_latency_ms >= 0.0
    assert response.total_latency_ms >= response.retrieval_latency_ms
    if strategy == "hybrid_rerank":
        assert response.retrieved_chunks[0].chunk.text.find("ERR-409") != -1
        assert response.rerank_latency_ms >= 0.0
