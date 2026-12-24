"""Unit tests for fixed/recursive and semantic chunking."""

from __future__ import annotations

import numpy as np
import pytest

from ragbench.chunking import RecursiveChunker, SemanticChunker, split_into_sentences
from ragbench.core.models import Document, DocumentPage


class _TopicMockEmbedder:
    """Deterministic embedder mapping keywords to orthogonal topic vectors."""

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        vectors = []
        for text in texts:
            lower = text.lower()
            if "database" in lower or "vector" in lower or "chroma" in lower:
                vectors.append([1.0, 0.0, 0.0])
            elif "weather" in lower or "rain" in lower or "cloud" in lower:
                vectors.append([0.0, 1.0, 0.0])
            else:
                vectors.append([0.0, 0.0, 1.0])
        return np.asarray(vectors, dtype=np.float32)


def _sample_doc() -> Document:
    text = (
        "# Vector Stores\n\n"
        "ChromaDB stores dense embeddings for fast approximate nearest neighbor search. "
        "Metadata filtering narrows search space before scoring.\n\n"
        "# Keyword Search\n\n"
        "BM25 scores exact term matches with inverse document frequency weighting. "
        "Hybrid search fuses dense and sparse rankings."
    )
    page = DocumentPage(
        doc_id="doc_001",
        filename="architecture.md",
        file_type="md",
        page_number=1,
        text=text,
        metadata={"source": "architecture.md", "page_number": 1},
    )
    return Document(
        doc_id="doc_001",
        filename="architecture.md",
        file_type="md",
        source_path="architecture.md",
        content_hash="abc123",
        pages=[page],
    )


def test_recursive_chunker_respects_size_and_metadata() -> None:
    doc = _sample_doc()
    chunker = RecursiveChunker(chunk_size=140, chunk_overlap=25)
    chunks = chunker.chunk_document(doc)

    assert len(chunks) >= 3
    for idx, chunk in enumerate(chunks):
        assert chunk.chunk_index == idx
        assert chunk.strategy == "fixed"
        assert chunk.doc_id == "doc_001"
        assert chunk.filename == "architecture.md"
        assert chunk.page_number == 1
        assert len(chunk.text) <= 140
        assert chunk.char_end >= chunk.char_start
        assert chunk.chroma_metadata()["page_number"] == 1


def test_recursive_chunker_invalid_params() -> None:
    with pytest.raises(ValueError):
        RecursiveChunker(chunk_size=0, chunk_overlap=0)
    with pytest.raises(ValueError):
        RecursiveChunker(chunk_size=100, chunk_overlap=100)


def test_semantic_chunker_splits_on_topic_shift() -> None:
    text = (
        "ChromaDB is a vector database built for embeddings. "
        "Vector search compares cosine similarity in dense space. "
        "Rain clouds form when warm air rises and cools. "
        "Heavy rain impacts outdoor weather measurements."
    )
    page = DocumentPage(
        doc_id="doc_sem",
        filename="topics.txt",
        file_type="txt",
        page_number=2,
        text=text,
    )
    chunker = SemanticChunker(
        embedder=_TopicMockEmbedder(),
        similarity_threshold=0.75,
        min_chunk_chars=40,
        max_chunk_chars=400,
    )
    chunks = chunker.chunk_page(page)

    assert len(chunks) == 2
    assert "ChromaDB" in chunks[0].text
    assert "Rain clouds" in chunks[1].text
    assert all(c.strategy == "semantic" for c in chunks)
    assert all(c.page_number == 2 for c in chunks)


def test_semantic_chunker_enforces_max_chunk_chars() -> None:
    sentences = [f"Vector database sentence number {i} with details." for i in range(12)]
    page = DocumentPage(
        doc_id="doc_max",
        filename="long.txt",
        file_type="txt",
        page_number=1,
        text=" ".join(sentences),
    )
    chunker = SemanticChunker(
        embedder=_TopicMockEmbedder(),
        similarity_threshold=0.75,
        min_chunk_chars=50,
        max_chunk_chars=180,
    )
    chunks = chunker.chunk_page(page)
    assert len(chunks) >= 3
    assert all(len(c.text) <= 180 for c in chunks)


def test_split_into_sentences_handles_empty() -> None:
    assert split_into_sentences("   \n\n ") == []
    sents = split_into_sentences("First sentence. Second sentence! Third?")
    assert len(sents) == 3
