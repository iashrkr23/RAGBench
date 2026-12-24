"""ChromaDB vector storage wrapper for chunk indexing and dense similarity search."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import chromadb
import numpy as np

from ragbench.core.config import VectorStoreConfig
from ragbench.core.logging_config import get_logger
from ragbench.core.models import Chunk, RetrievedChunk

logger = get_logger(__name__)


def _distance_to_similarity(distance: float, metric: str) -> float:
    """Convert Chroma distance into a monotonically higher-is-better score."""
    if metric == "cosine":
        return float(max(-1.0, min(1.0, 1.0 - distance)))
    if metric == "l2":
        return float(1.0 / (1.0 + max(0.0, distance)))
    # inner product in chroma returns 1 - dot or -dot depending on backend; negate distance
    return float(-distance)


class ChromaVectorStore:
    """Persistent or in-memory ChromaDB collection wrapper for RAGBench chunks."""

    def __init__(
        self,
        collection_name: str = "ragbench_default",
        persist_directory: str | Path | None = "data/chroma",
        distance_metric: str = "cosine",
        in_memory: bool = False,
    ) -> None:
        if distance_metric not in {"cosine", "l2", "ip"}:
            raise ValueError(f"Unsupported distance_metric: '{distance_metric}'.")

        self.collection_name = collection_name
        self.distance_metric = distance_metric
        self.in_memory = in_memory

        if in_memory or persist_directory is None:
            self._client = chromadb.EphemeralClient()
            self.persist_directory = None
        else:
            path = Path(persist_directory)
            path.mkdir(parents=True, exist_ok=True)
            self.persist_directory = str(path)
            self._client = chromadb.PersistentClient(path=self.persist_directory)

        self._collection = self._get_or_create_collection()

    @classmethod
    def from_config(
        cls,
        config: VectorStoreConfig,
        collection_suffix: str = "default",
        in_memory: bool = False,
    ) -> ChromaVectorStore:
        """Construct from VectorStoreConfig."""
        return cls(
            collection_name=f"{config.collection_prefix}_{collection_suffix}",
            persist_directory=None if in_memory else config.persist_directory,
            distance_metric=config.distance_metric,
            in_memory=in_memory,
        )

    def _get_or_create_collection(self) -> Any:
        return self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": self.distance_metric},
        )

    def reset(self) -> None:
        """Delete and recreate the underlying collection for clean re-indexing."""
        try:
            self._client.delete_collection(name=self.collection_name)
        except Exception:
            pass
        self._collection = self._get_or_create_collection()

    def count(self) -> int:
        """Return number of indexed chunks in this collection."""
        return int(self._collection.count())

    def add_chunks(
        self,
        chunks: list[Chunk],
        embeddings: np.ndarray,
        batch_size: int = 256,
    ) -> None:
        """Upsert chunks and their dense embeddings into ChromaDB."""
        if not chunks:
            return
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"Chunk count ({len(chunks)}) does not match embedding count ({len(embeddings)})."
            )

        for start in range(0, len(chunks), batch_size):
            end = start + batch_size
            batch_chunks = chunks[start:end]
            batch_embs = embeddings[start:end].tolist()
            self._collection.upsert(
                ids=[c.chunk_id for c in batch_chunks],
                embeddings=batch_embs,
                documents=[c.text for c in batch_chunks],
                metadatas=[c.chroma_metadata() for c in batch_chunks],
            )
        logger.info(
            "Indexed %d chunks into Chroma collection '%s' (total=%d)",
            len(chunks),
            self.collection_name,
            self.count(),
        )

    def query(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        where: dict[str, Any] | None = None,
    ) -> list[RetrievedChunk]:
        """Run dense vector similarity search and return ranked RetrievedChunks."""
        total = self.count()
        if total == 0:
            return []

        n_results = min(top_k, total)
        kwargs: dict[str, Any] = {
            "query_embeddings": [query_embedding.tolist()],
            "n_results": n_results,
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            kwargs["where"] = where

        raw = self._collection.query(**kwargs)
        ids = (raw.get("ids") or [[]])[0]
        docs = (raw.get("documents") or [[]])[0]
        metas = (raw.get("metadatas") or [[]])[0]
        dists = (raw.get("distances") or [[]])[0]

        results: list[RetrievedChunk] = []
        for rank_idx, (chunk_id, text, meta, dist) in enumerate(
            zip(ids, docs, metas, dists), start=1
        ):
            meta_dict = dict(meta or {})
            similarity = _distance_to_similarity(float(dist), self.distance_metric)
            chunk = Chunk(
                chunk_id=str(chunk_id),
                doc_id=str(meta_dict.get("doc_id", "")),
                filename=str(meta_dict.get("filename", "")),
                page_number=int(meta_dict.get("page_number", 1)),
                chunk_index=int(meta_dict.get("chunk_index", 0)),
                text=str(text),
                char_start=int(meta_dict.get("char_start", 0)),
                char_end=int(meta_dict.get("char_end", len(str(text)))),
                strategy=str(meta_dict.get("strategy", "fixed")),
                metadata=meta_dict,
            )
            results.append(
                RetrievedChunk(
                    chunk=chunk,
                    score=similarity,
                    rank=rank_idx,
                    retriever="dense",
                    component_scores={"dense": similarity, "distance": float(dist)},
                )
            )
        return results
