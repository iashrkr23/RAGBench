"""Embedding generation backends and device resolution."""

from ragbench.embeddings.embedder import SentenceTransformerEmbedder, resolve_device

__all__ = ["SentenceTransformerEmbedder", "resolve_device"]
