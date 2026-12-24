"""Unit tests for configuration loading and validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from ragbench.core.config import (
    ChunkingConfig,
    EvaluationThresholds,
    RetrievalConfig,
    VectorStoreConfig,
    load_config,
)


def test_load_default_config(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Default YAML config loads cleanly with expected baseline defaults."""
    for var in (
        "GEMINI_API_KEY",
        "RAGBENCH_LLM_MODEL",
        "RAGBENCH_CHROMA_DIR",
        "RAGBENCH_EMBEDDING_MODEL",
        "RAGBENCH_RERANKER_MODEL",
        "RAGBENCH_LOG_LEVEL",
    ):
        monkeypatch.delenv(var, raising=False)

    config = load_config(env_file=tmp_path / "missing.env")

    assert config.chunking.chunk_size == 512
    assert config.chunking.chunk_overlap == 64
    assert config.retrieval.top_k == 5
    assert config.retrieval.candidate_k == 20
    assert config.retrieval.rrf_k == 60
    assert config.generation.provider == "gemini"
    assert config.generation.api_key is None
    assert config.evaluation.k_values == [1, 3, 5]


def test_env_overrides_and_placeholder_ignored(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Env vars override YAML values, while placeholder API keys are ignored."""
    monkeypatch.setenv("GEMINI_API_KEY", "your_gemini_api_key_here")
    monkeypatch.setenv("RAGBENCH_LOG_LEVEL", "debug")
    monkeypatch.setenv("RAGBENCH_CHROMA_DIR", "custom/chroma")

    config = load_config(env_file=tmp_path / "missing.env")
    assert config.generation.api_key is None
    assert config.log_level == "DEBUG"
    assert config.vectorstore.persist_directory == "custom/chroma"

    monkeypatch.setenv("GEMINI_API_KEY", "real-test-key-value")
    config_with_key = load_config(env_file=tmp_path / "missing.env")
    assert config_with_key.generation.api_key == "real-test-key-value"


def test_missing_config_file_raises(tmp_path: Path) -> None:
    """Loading a nonexistent YAML config file fails loudly."""
    with pytest.raises(FileNotFoundError):
        load_config(config_path=tmp_path / "nonexistent.yaml")


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"chunk_size": 0}, "chunk_size"),
        ({"chunk_size": 100, "chunk_overlap": 100}, "chunk_overlap"),
        ({"semantic_similarity_threshold": 1.5}, "semantic_similarity_threshold"),
    ],
)
def test_invalid_chunking_config_raises(kwargs: dict, match: str) -> None:
    """ChunkingConfig enforces valid sizes, overlaps, and thresholds."""
    with pytest.raises(ValueError, match=match):
        ChunkingConfig(**kwargs)


def test_invalid_retrieval_and_vectorstore_config_raises() -> None:
    """Retrieval and VectorStore configs reject inconsistent parameters."""
    with pytest.raises(ValueError, match="candidate_k"):
        RetrievalConfig(top_k=10, candidate_k=5)

    with pytest.raises(ValueError, match="At least one retrieval weight"):
        RetrievalConfig(dense_weight=0.0, bm25_weight=0.0)

    with pytest.raises(ValueError, match="distance_metric"):
        VectorStoreConfig(distance_metric="manhattan")

    with pytest.raises(ValueError, match="min_recall_at_5"):
        EvaluationThresholds(min_recall_at_5=1.2)
