"""Shared domain data models for RAGBench."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class DocumentPage:
    """Single extracted page or logical section from a source document."""

    doc_id: str
    filename: str
    file_type: str
    page_number: int
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Document:
    """Complete ingested document with extracted pages and provenance metadata."""

    doc_id: str
    filename: str
    file_type: str
    source_path: str
    content_hash: str
    pages: list[DocumentPage]
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def full_text(self) -> str:
        """Return concatenated page text separated by double newlines."""
        return "\n\n".join(page.text for page in self.pages if page.text)

    @property
    def page_count(self) -> int:
        """Return total number of extracted pages."""
        return len(self.pages)


@dataclass
class Chunk:
    """Text chunk derived from a DocumentPage with preserved source provenance."""

    chunk_id: str
    doc_id: str
    filename: str
    page_number: int
    chunk_index: int
    text: str
    char_start: int
    char_end: int
    strategy: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def chroma_metadata(self) -> dict[str, str | int | float | bool]:
        """Return flat, ChromaDB-compatible metadata primitives."""
        base: dict[str, str | int | float | bool] = {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "filename": self.filename,
            "page_number": int(self.page_number),
            "chunk_index": int(self.chunk_index),
            "char_start": int(self.char_start),
            "char_end": int(self.char_end),
            "strategy": self.strategy,
        }
        for key, value in self.metadata.items():
            if isinstance(value, (str, int, float, bool)):
                base[key] = value
            elif value is not None:
                base[key] = str(value)
        return base


@dataclass
class RetrievedChunk:
    """Chunk returned by a retriever or reranker with scoring details."""

    chunk: Chunk
    score: float
    rank: int
    retriever: str
    component_scores: dict[str, float] = field(default_factory=dict)


@dataclass
class Citation:
    """Source citation linked to a retrieved chunk used in generation."""

    chunk_id: str
    doc_id: str
    filename: str
    page_number: int
    excerpt: str
    score: float


@dataclass
class RAGResponse:
    """Structured output of a RAG pipeline run including operational telemetry."""

    query: str
    config_name: str
    answer: str
    citations: list[Citation]
    retrieved_chunks: list[RetrievedChunk]
    retrieval_latency_ms: float
    rerank_latency_ms: float
    generation_latency_ms: float
    total_latency_ms: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0
    model_name: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
