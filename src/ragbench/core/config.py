"""Configuration management for RAGBench.

Loads default experimental parameters from a YAML file and applies
environment variable overrides for credentials and runtime settings.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[3] / "configs" / "default.yaml"


@dataclass
class ChunkingConfig:
    """Parameters controlling fixed/recursive and semantic chunking."""

    chunk_size: int = 512
    chunk_overlap: int = 64
    semantic_similarity_threshold: float = 0.75
    semantic_min_chunk_chars: int = 150
    semantic_max_chunk_chars: int = 1200

    def __post_init__(self) -> None:
        if self.chunk_size <= 0:
            raise ValueError("chunk_size must be a positive integer.")
        if self.chunk_overlap < 0:
            raise ValueError("chunk_overlap cannot be negative.")
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size.")
        if not 0.0 <= self.semantic_similarity_threshold <= 1.0:
            raise ValueError("semantic_similarity_threshold must be between 0.0 and 1.0.")
        if self.semantic_min_chunk_chars <= 0:
            raise ValueError("semantic_min_chunk_chars must be positive.")
        if self.semantic_max_chunk_chars < self.semantic_min_chunk_chars:
            raise ValueError(
                "semantic_max_chunk_chars must be >= semantic_min_chunk_chars."
            )


@dataclass
class EmbeddingConfig:
    """Parameters for Sentence Transformer embedding generation."""

    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    batch_size: int = 32
    normalize_embeddings: bool = True
    device: str = "auto"
    enable_query_cache: bool = True

    def __post_init__(self) -> None:
        if not self.model_name.strip():
            raise ValueError("embedding.model_name cannot be empty.")
        if self.batch_size <= 0:
            raise ValueError("embedding.batch_size must be positive.")
        if self.device not in {"auto", "cpu", "cuda", "mps"}:
            raise ValueError("embedding.device must be 'auto', 'cpu', 'cuda', or 'mps'.")


@dataclass
class VectorStoreConfig:
    """Parameters for ChromaDB vector storage."""

    persist_directory: str = "data/chroma"
    collection_prefix: str = "ragbench"
    distance_metric: str = "cosine"

    def __post_init__(self) -> None:
        allowed_metrics = {"cosine", "l2", "ip"}
        if self.distance_metric not in allowed_metrics:
            raise ValueError(
                f"distance_metric must be one of {sorted(allowed_metrics)}, "
                f"got '{self.distance_metric}'."
            )


@dataclass
class RetrievalConfig:
    """Parameters for dense, BM25, and hybrid RRF retrieval."""

    top_k: int = 5
    candidate_k: int = 20
    rrf_k: int = 60
    dense_weight: float = 0.5
    bm25_weight: float = 0.5

    def __post_init__(self) -> None:
        if self.top_k <= 0:
            raise ValueError("retrieval.top_k must be positive.")
        if self.candidate_k < self.top_k:
            raise ValueError("retrieval.candidate_k must be >= retrieval.top_k.")
        if self.rrf_k <= 0:
            raise ValueError("retrieval.rrf_k must be positive.")
        if self.dense_weight < 0 or self.bm25_weight < 0:
            raise ValueError("Retrieval weights cannot be negative.")
        if self.dense_weight == 0 and self.bm25_weight == 0:
            raise ValueError("At least one retrieval weight must be > 0.")


@dataclass
class RerankingConfig:
    """Parameters for Cross-Encoder reranking."""

    model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    top_k: int = 5
    batch_size: int = 32
    device: str = "auto"
    enable_cache: bool = True

    def __post_init__(self) -> None:
        if not self.model_name.strip():
            raise ValueError("reranking.model_name cannot be empty.")
        if self.top_k <= 0:
            raise ValueError("reranking.top_k must be positive.")
        if self.batch_size <= 0:
            raise ValueError("reranking.batch_size must be positive.")
        if self.device not in {"auto", "cpu", "cuda", "mps"}:
            raise ValueError("reranking.device must be 'auto', 'cpu', 'cuda', or 'mps'.")


@dataclass
class GenerationConfig:
    """Parameters for LLM answer generation (credentials come from env vars)."""

    provider: str = "gemini"
    model_name: str = "gemini-2.5-flash"
    temperature: float = 0.1
    max_output_tokens: int = 1024
    api_key: str | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if not 0.0 <= self.temperature <= 2.0:
            raise ValueError("generation.temperature must be between 0.0 and 2.0.")
        if self.max_output_tokens <= 0:
            raise ValueError("generation.max_output_tokens must be positive.")


@dataclass
class EvaluationThresholds:
    """Minimum acceptable metric thresholds enforced by CI quality gates."""

    min_recall_at_5: float = 0.65
    min_precision_at_5: float = 0.20
    min_mrr: float = 0.50
    min_ndcg_at_5: float = 0.55

    def __post_init__(self) -> None:
        for name, value in (
            ("min_recall_at_5", self.min_recall_at_5),
            ("min_precision_at_5", self.min_precision_at_5),
            ("min_mrr", self.min_mrr),
            ("min_ndcg_at_5", self.min_ndcg_at_5),
        ):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between 0.0 and 1.0.")


@dataclass
class EvaluationConfig:
    """Evaluation settings and quality gate thresholds."""

    k_values: list[int] = field(default_factory=lambda: [1, 3, 5])
    thresholds: EvaluationThresholds = field(default_factory=EvaluationThresholds)

    def __post_init__(self) -> None:
        if not self.k_values or any(k <= 0 for k in self.k_values):
            raise ValueError("evaluation.k_values must contain positive integers.")


@dataclass
class AbstentionConfig:
    """Configurable retrieval confidence thresholds for abstention gating."""

    enable_confidence_gating: bool = False
    min_dense_score: float = 0.25
    min_rerank_score: float = -2.0
    min_hybrid_rrf_score: float = 0.012
    min_query_term_overlap: float = 0.15

    def __post_init__(self) -> None:
        if not 0.0 <= self.min_query_term_overlap <= 1.0:
            raise ValueError("abstention.min_query_term_overlap must be between 0.0 and 1.0.")
        if self.min_hybrid_rrf_score < 0.0:
            raise ValueError("abstention.min_hybrid_rrf_score cannot be negative.")


@dataclass
class AppConfig:
    """Top-level application configuration object."""

    chunking: ChunkingConfig = field(default_factory=ChunkingConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    vectorstore: VectorStoreConfig = field(default_factory=VectorStoreConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    reranking: RerankingConfig = field(default_factory=RerankingConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    abstention: AbstentionConfig = field(default_factory=AbstentionConfig)
    log_level: str = "INFO"


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping at top level in {path}.")
    return data


def _apply_env_overrides(config: AppConfig) -> AppConfig:
    """Override runtime and sensitive settings from environment variables."""
    if api_key := os.getenv("GEMINI_API_KEY"):
        cleaned = api_key.strip()
        if cleaned and cleaned != "your_gemini_api_key_here":
            config.generation.api_key = cleaned
    if llm_model := os.getenv("RAGBENCH_LLM_MODEL"):
        config.generation.model_name = llm_model.strip()
    if chroma_dir := os.getenv("RAGBENCH_CHROMA_DIR"):
        config.vectorstore.persist_directory = chroma_dir.strip()
    if emb_model := os.getenv("RAGBENCH_EMBEDDING_MODEL"):
        config.embedding.model_name = emb_model.strip()
    if rerank_model := os.getenv("RAGBENCH_RERANKER_MODEL"):
        config.reranking.model_name = rerank_model.strip()
    if log_level := os.getenv("RAGBENCH_LOG_LEVEL"):
        config.log_level = log_level.strip().upper()
    return config


def load_config(
    config_path: Path | None = None,
    env_file: Path | None = None,
) -> AppConfig:
    """Load configuration from YAML, then apply .env and process env overrides."""
    load_dotenv(dotenv_path=env_file, override=False)

    path = config_path or DEFAULT_CONFIG_PATH
    raw = _read_yaml(path)

    eval_raw = dict(raw.get("evaluation", {}))
    thresholds_raw = eval_raw.pop("thresholds", {})
    thresholds = EvaluationThresholds(**thresholds_raw)
    evaluation = EvaluationConfig(**eval_raw, thresholds=thresholds)

    config = AppConfig(
        chunking=ChunkingConfig(**raw.get("chunking", {})),
        embedding=EmbeddingConfig(**raw.get("embedding", {})),
        vectorstore=VectorStoreConfig(**raw.get("vectorstore", {})),
        retrieval=RetrievalConfig(**raw.get("retrieval", {})),
        reranking=RerankingConfig(**raw.get("reranking", {})),
        generation=GenerationConfig(**raw.get("generation", {})),
        evaluation=evaluation,
        abstention=AbstentionConfig(**raw.get("abstention", {})),
        log_level=str(raw.get("logging", {}).get("level", "INFO")).upper(),
    )
    return _apply_env_overrides(config)
