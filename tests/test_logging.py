"""Unit tests for centralized logging configuration."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from ragbench.core.logging_config import get_logger, setup_logging


def test_setup_logging_creates_file_and_logs(tmp_path: Path) -> None:
    """setup_logging configures stream and file handlers at the requested level."""
    log_path = tmp_path / "logs" / "ragbench.log"
    logger = setup_logging(level="DEBUG", log_file=log_path)

    assert logger.level == logging.DEBUG
    assert len(logger.handlers) == 2

    child = get_logger("test_module")
    assert child.name == "ragbench.test_module"
    child.debug("phase 1 verification message")

    for handler in logger.handlers:
        handler.flush()
        handler.close()
    logger.handlers.clear()

    assert log_path.exists()
    content = log_path.read_text(encoding="utf-8")
    assert "phase 1 verification message" in content


def test_invalid_log_level_raises() -> None:
    """Invalid logging level names raise a clear ValueError."""
    with pytest.raises(ValueError, match="Invalid log level"):
        setup_logging(level="NOT_A_LEVEL")
