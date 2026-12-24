"""Document loading orchestrator from disk paths or uploaded byte streams."""

from __future__ import annotations

from pathlib import Path

from ragbench.core.logging_config import get_logger
from ragbench.core.models import Document
from ragbench.extraction.extractors import extract_document_pages, infer_title
from ragbench.ingestion.validator import (
    ALLOWED_EXTENSIONS,
    DEFAULT_MAX_FILE_SIZE_BYTES,
    DocumentValidationError,
    build_doc_id,
    validate_document_bytes,
)

logger = get_logger(__name__)


class DocumentLoader:
    """Validates and extracts PDF, DOCX, TXT, and Markdown documents."""

    def __init__(self, max_file_size_bytes: int = DEFAULT_MAX_FILE_SIZE_BYTES) -> None:
        self.max_file_size_bytes = max_file_size_bytes

    def load_bytes(
        self,
        filename: str,
        content: bytes,
        source_path: str | None = None,
    ) -> Document:
        """Load and validate an in-memory document (e.g. from Streamlit uploader)."""
        safe_name, file_type, content_hash = validate_document_bytes(
            filename=filename,
            content=content,
            max_size_bytes=self.max_file_size_bytes,
        )
        doc_id = build_doc_id(safe_name, content_hash)
        pages, doc_meta = extract_document_pages(
            content=content,
            doc_id=doc_id,
            filename=safe_name,
            file_type=file_type,
        )
        if not pages:
            raise DocumentValidationError(
                f"No extractable text found in document '{safe_name}'."
            )

        doc_meta.setdefault("title", infer_title(safe_name, doc_meta))
        doc_meta["page_count"] = len(pages)
        doc_meta["total_chars"] = sum(len(p.text) for p in pages)

        logger.info(
            "Loaded document '%s' (type=%s, pages=%d, chars=%d)",
            safe_name,
            file_type,
            len(pages),
            doc_meta["total_chars"],
        )
        return Document(
            doc_id=doc_id,
            filename=safe_name,
            file_type=file_type,
            source_path=source_path or safe_name,
            content_hash=content_hash,
            pages=pages,
            metadata=doc_meta,
        )

    def load_file(self, path: Path | str) -> Document:
        """Load and validate a document from a local filesystem path."""
        file_path = Path(path)
        if not file_path.exists() or not file_path.is_file():
            raise FileNotFoundError(f"Document not found: {file_path}")
        if file_path.stat().st_size > self.max_file_size_bytes:
            raise DocumentValidationError(
                f"Document '{file_path.name}' exceeds size limit of {self.max_file_size_bytes} bytes."
            )
        content = file_path.read_bytes()
        return self.load_bytes(
            filename=file_path.name,
            content=content,
            source_path=str(file_path.resolve()),
        )

    def load_directory(self, directory: Path | str, recursive: bool = True) -> list[Document]:
        """Load all supported documents in a directory in deterministic sorted order."""
        root = Path(directory)
        if not root.exists() or not root.is_dir():
            raise FileNotFoundError(f"Directory not found: {root}")

        pattern = "**/*" if recursive else "*"
        candidates = sorted(
            p
            for p in root.glob(pattern)
            if p.is_file() and p.suffix.lower() in ALLOWED_EXTENSIONS
        )
        documents: list[Document] = []
        for path in candidates:
            documents.append(self.load_file(path))
        logger.info("Loaded %d documents from '%s'", len(documents), root)
        return documents
