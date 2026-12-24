"""Recursive/fixed-size text chunker with overlap and metadata preservation."""

from __future__ import annotations

import re
from typing import Iterable

from ragbench.core.config import ChunkingConfig
from ragbench.core.models import Chunk, Document, DocumentPage

DEFAULT_SEPARATORS: tuple[str, ...] = ("\n\n", "\n", ". ", " ", "")
_MD_HEADING_RE = re.compile(r"^(#{1,4})\s+(.+)$", flags=re.MULTILINE)


def _split_text_recursive(
    text: str,
    chunk_size: int,
    separators: tuple[str, ...],
) -> list[str]:
    """Split text into pieces <= chunk_size using the coarsest available separator."""
    if len(text) <= chunk_size:
        return [text] if text.strip() else []

    if not separators:
        return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]

    sep = separators[0]
    remaining_seps = separators[1:]

    if sep == "":
        return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]

    parts = text.split(sep)
    if len(parts) == 1:
        return _split_text_recursive(text, chunk_size, remaining_seps)

    pieces: list[str] = []
    current = ""
    for idx, part in enumerate(parts):
        candidate_piece = part if idx == 0 else f"{sep}{part}"
        # Strip leading separator when starting a fresh buffer
        if not current:
            segment = part
        else:
            segment = candidate_piece

        if len(current) + len(segment) <= chunk_size:
            current += segment
        else:
            if current.strip():
                pieces.append(current)
            if len(part) > chunk_size:
                pieces.extend(_split_text_recursive(part, chunk_size, remaining_seps))
                current = ""
            else:
                current = part

    if current.strip():
        pieces.append(current)
    return pieces


def _apply_overlap(pieces: list[str], chunk_size: int, chunk_overlap: int) -> list[str]:
    """Prepend up to chunk_overlap trailing characters from previous piece."""
    if chunk_overlap <= 0 or len(pieces) <= 1:
        return [p.strip() for p in pieces if p.strip()]

    merged: list[str] = []
    for idx, piece in enumerate(pieces):
        clean_piece = piece.strip()
        if not clean_piece:
            continue
        if idx == 0 or not merged:
            merged.append(clean_piece)
            continue

        prev = merged[-1]
        tail = prev[-chunk_overlap:].lstrip()
        if tail and not clean_piece.startswith(tail):
            available = chunk_size - len(clean_piece) - 1
            if available > 0:
                clipped_tail = tail[-available:].lstrip()
                combined = f"{clipped_tail} {clean_piece}".strip()
            else:
                combined = clean_piece
        else:
            combined = clean_piece
        merged.append(combined)
    return merged


def _nearest_heading(text: str, offset: int) -> str | None:
    """Return the closest Markdown heading before offset, if any."""
    last_heading: str | None = None
    for match in _MD_HEADING_RE.finditer(text):
        if match.start() <= offset:
            last_heading = match.group(2).strip()
        else:
            break
    return last_heading


class RecursiveChunker:
    """Baseline recursive fixed-size chunker preserving page and source metadata."""

    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 64,
        separators: tuple[str, ...] = DEFAULT_SEPARATORS,
    ) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive.")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must satisfy 0 <= chunk_overlap < chunk_size.")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators

    @classmethod
    def from_config(cls, config: ChunkingConfig) -> RecursiveChunker:
        """Construct from ChunkingConfig."""
        return cls(chunk_size=config.chunk_size, chunk_overlap=config.chunk_overlap)

    def chunk_page(self, page: DocumentPage, start_index: int = 0) -> list[Chunk]:
        """Split a single DocumentPage into overlapping Chunks."""
        if not page.text.strip():
            return []

        raw_pieces = _split_text_recursive(page.text, self.chunk_size, self.separators)
        texts = _apply_overlap(raw_pieces, self.chunk_size, self.chunk_overlap)

        chunks: list[Chunk] = []
        search_cursor = 0
        for offset_idx, chunk_text in enumerate(texts):
            chunk_index = start_index + offset_idx
            # Locate non-overlap anchor to estimate char_start/char_end accurately
            anchor = chunk_text[-min(len(chunk_text), 40) :]
            found_at = page.text.find(anchor, max(0, search_cursor - self.chunk_overlap))
            if found_at != -1:
                char_end = found_at + len(anchor)
                char_start = max(0, char_end - len(chunk_text))
                search_cursor = char_end
            else:
                char_start = min(search_cursor, max(0, len(page.text) - 1))
                char_end = min(len(page.text), char_start + len(chunk_text))
                search_cursor = char_end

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
                    chunk_id=f"{page.doc_id}::p{page.page_number}::fixed::{chunk_index}",
                    doc_id=page.doc_id,
                    filename=page.filename,
                    page_number=page.page_number,
                    chunk_index=chunk_index,
                    text=chunk_text,
                    char_start=char_start,
                    char_end=char_end,
                    strategy="fixed",
                    metadata=meta,
                )
            )
        return chunks

    def chunk_document(self, document: Document) -> list[Chunk]:
        """Chunk all pages of a Document while preserving global chunk ordering."""
        all_chunks: list[Chunk] = []
        for page in document.pages:
            page_chunks = self.chunk_page(page, start_index=len(all_chunks))
            all_chunks.extend(page_chunks)
        return all_chunks

    def chunk_documents(self, documents: Iterable[Document]) -> list[Chunk]:
        """Chunk a collection of Documents."""
        chunks: list[Chunk] = []
        for doc in documents:
            chunks.extend(self.chunk_document(doc))
        return chunks
