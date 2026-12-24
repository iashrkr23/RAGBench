"""BM25 keyword retriever using rank-bm25."""

from __future__ import annotations

import re
from typing import Callable

from rank_bm25 import BM25Okapi

from ragbench.core.models import Chunk, RetrievedChunk

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def default_tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer preserving numbers, dates, and identifiers."""
    return _TOKEN_RE.findall(text.lower())


class BM25Retriever:
    """In-memory BM25Okapi lexical retriever over indexed Chunks."""

    def __init__(
        self,
        chunks: list[Chunk] | None = None,
        tokenizer: Callable[[str], list[str]] = default_tokenize,
    ) -> None:
        self.tokenizer = tokenizer
        self._chunks: list[Chunk] = []
        self._bm25: BM25Okapi | None = None
        if chunks:
            self.index(chunks)

    def index(self, chunks: list[Chunk]) -> None:
        """Build or rebuild the BM25 inverted index from chunks."""
        self._chunks = list(chunks)
        if not self._chunks:
            self._bm25 = None
            return
        tokenized_corpus = [self.tokenizer(chunk.text) for chunk in self._chunks]
        self._bm25 = BM25Okapi(tokenized_corpus)

    def count(self) -> int:
        """Return number of indexed chunks."""
        return len(self._chunks)

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        """Retrieve top_k chunks ranked by BM25Okapi score."""
        if not query.strip():
            raise ValueError("Query cannot be empty.")
        if top_k <= 0:
            raise ValueError("top_k must be positive.")
        if not self._chunks or self._bm25 is None:
            return []

        tokens = self.tokenizer(query)
        if not tokens:
            return []

        scores = self._bm25.get_scores(tokens)
        # Sort indices descending by BM25 score; break ties by original chunk order
        ranked_indices = sorted(
            range(len(self._chunks)),
            key=lambda idx: (-float(scores[idx]), idx),
        )

        results: list[RetrievedChunk] = []
        for idx in ranked_indices[:top_k]:
            score = float(scores[idx])
            if score <= 0.0 and results:
                # Avoid padding with zero-match documents if we already have positive hits
                continue
            results.append(
                RetrievedChunk(
                    chunk=self._chunks[idx],
                    score=score,
                    rank=len(results) + 1,
                    retriever="bm25",
                    component_scores={"bm25": score},
                )
            )
        return results
