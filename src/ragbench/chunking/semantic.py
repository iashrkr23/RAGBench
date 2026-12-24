"""Semantic chunker using sentence embedding similarity and topic boundaries."""

from __future__ import annotations

import re
from typing import Iterable, Protocol

import numpy as np

from ragbench.chunking.fixed import RecursiveChunker, _nearest_heading
from ragbench.core.config import ChunkingConfig
from ragbench.core.models import Chunk, Document, DocumentPage

_SENTENCE_SPLIT_RE = re.compile(
    r"(?:\n{2,})|(?<=[.!?])\s+(?=[A-Z0-9\"'\(\[#])"
)


class TextEmbedder(Protocol):
    """Protocol for any embedding backend capable of encoding a list of strings."""

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """Encode texts into a 2D float32 numpy array of shape (N, D)."""


def split_into_sentences(text: str) -> list[str]:
    """Split text into clean, non-empty sentences or paragraph units."""
    if not text.strip():
        return []
    raw = _SENTENCE_SPLIT_RE.split(text.strip())
    sentences: list[str] = []
    for item in raw:
        # Further split long multi-line blocks on single newlines if they look like headings/bullets
        for sub in item.split("\n"):
            cleaned = sub.strip()
            if cleaned:
                sentences.append(cleaned)
    return sentences


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Compute cosine similarity between two 1D vectors safely."""
    norm_a = float(np.linalg.norm(vec_a))
    norm_b = float(np.linalg.norm(vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return float(np.dot(vec_a, vec_b) / (norm_a * norm_b))


class SemanticChunker:
    """Topic-aware chunker splitting at drops in adjacent sentence embedding similarity."""

    def __init__(
        self,
        embedder: TextEmbedder,
        similarity_threshold: float = 0.75,
        min_chunk_chars: int = 150,
        max_chunk_chars: int = 1200,
    ) -> None:
        if not 0.0 <= similarity_threshold <= 1.0:
            raise ValueError("similarity_threshold must be between 0.0 and 1.0.")
        if min_chunk_chars <= 0:
            raise ValueError("min_chunk_chars must be positive.")
        if max_chunk_chars < min_chunk_chars:
            raise ValueError("max_chunk_chars must be >= min_chunk_chars.")

        self.embedder = embedder
        self.similarity_threshold = similarity_threshold
        self.min_chunk_chars = min_chunk_chars
        self.max_chunk_chars = max_chunk_chars
        self._fallback_chunker = RecursiveChunker(
            chunk_size=max_chunk_chars,
            chunk_overlap=min(64, max_chunk_chars // 4),
        )

    @classmethod
    def from_config(cls, embedder: TextEmbedder, config: ChunkingConfig) -> SemanticChunker:
        """Construct from ChunkingConfig and an embedder instance."""
        return cls(
            embedder=embedder,
            similarity_threshold=config.semantic_similarity_threshold,
            min_chunk_chars=config.semantic_min_chunk_chars,
            max_chunk_chars=config.semantic_max_chunk_chars,
        )

    def _group_sentences(self, sentences: list[str]) -> list[str]:
        """Group sentences into semantically coherent chunks."""
        if not sentences:
            return []
        if len(sentences) == 1:
            if len(sentences[0]) <= self.max_chunk_chars:
                return sentences
            return [
                c.text
                for c in self._fallback_chunker.chunk_page(
                    DocumentPage(
                        doc_id="tmp",
                        filename="tmp",
                        file_type="txt",
                        page_number=1,
                        text=sentences[0],
                    )
                )
            ]

        embeddings = self.embedder.embed_texts(sentences)
        groups: list[list[str]] = [[sentences[0]]]
        current_len = len(sentences[0])

        for idx in range(1, len(sentences)):
            sentence = sentences[idx]
            sim = cosine_similarity(embeddings[idx - 1], embeddings[idx])
            projected_len = current_len + 1 + len(sentence)

            # Force split if adding sentence exceeds max_chunk_chars
            exceeds_max = projected_len > self.max_chunk_chars and current_len > 0
            # Topic shift split when similarity drops below threshold and min size reached
            topic_shift = (
                sim < self.similarity_threshold and current_len >= self.min_chunk_chars
            )

            if exceeds_max or topic_shift:
                groups.append([sentence])
                current_len = len(sentence)
            else:
                groups[-1].append(sentence)
                current_len = projected_len

        result_texts: list[str] = []
        for group in groups:
            joined = " ".join(group).strip()
            if len(joined) <= self.max_chunk_chars:
                result_texts.append(joined)
            else:
                # Split oversized single-sentence group cleanly
                sub_chunks = self._fallback_chunker.chunk_page(
                    DocumentPage(
                        doc_id="tmp",
                        filename="tmp",
                        file_type="txt",
                        page_number=1,
                        text=joined,
                    )
                )
                result_texts.extend(c.text for c in sub_chunks)
        return result_texts

    def chunk_page(self, page: DocumentPage, start_index: int = 0) -> list[Chunk]:
        """Split a DocumentPage into semantic Chunks."""
        sentences = split_into_sentences(page.text)
        if not sentences:
            return []

        texts = self._group_sentences(sentences)
        chunks: list[Chunk] = []
        cursor = 0
        for offset_idx, chunk_text in enumerate(texts):
            chunk_index = start_index + offset_idx
            anchor = chunk_text[: min(len(chunk_text), 40)]
            found_at = page.text.find(anchor, cursor)
            if found_at != -1:
                char_start = found_at
                char_end = min(len(page.text), char_start + len(chunk_text))
                cursor = char_end
            else:
                char_start = min(cursor, max(0, len(page.text) - 1))
                char_end = min(len(page.text), char_start + len(chunk_text))
                cursor = char_end

            meta = dict(page.metadata)
            meta["source"] = page.filename
            meta["file_type"] = page.file_type
            meta["page_number"] = page.page_number
            if page.file_type == "md":
                heading = _nearest_heading(page.text, char_start)
                if heading:
                    meta["section"] = heading

            chunks.append(
                Chunk(
                    chunk_id=f"{page.doc_id}::p{page.page_number}::semantic::{chunk_index}",
                    doc_id=page.doc_id,
                    filename=page.filename,
                    page_number=page.page_number,
                    chunk_index=chunk_index,
                    text=chunk_text,
                    char_start=char_start,
                    char_end=char_end,
                    strategy="semantic",
                    metadata=meta,
                )
            )
        return chunks

    def chunk_document(self, document: Document) -> list[Chunk]:
        """Chunk all pages of a Document semantically."""
        all_chunks: list[Chunk] = []
        for page in document.pages:
            all_chunks.extend(self.chunk_page(page, start_index=len(all_chunks)))
        return all_chunks

    def chunk_documents(self, documents: Iterable[Document]) -> list[Chunk]:
        """Chunk a collection of Documents semantically."""
        chunks: list[Chunk] = []
        for doc in documents:
            chunks.extend(self.chunk_document(doc))
        return chunks
