"""Safe document validation and filename sanitization."""

from __future__ import annotations

import hashlib
import re
import zipfile
from io import BytesIO
from pathlib import Path

ALLOWED_EXTENSIONS: frozenset[str] = frozenset({".pdf", ".docx", ".txt", ".md", ".markdown"})
DEFAULT_MAX_FILE_SIZE_BYTES = 50 * 1024 * 1024  # 50 MB


class DocumentValidationError(ValueError):
    """Raised when an input document fails safety or format validation."""


def sanitize_filename(filename: str) -> str:
    """Return a safe single-segment filename without path traversal characters."""
    if not filename or "\x00" in filename:
        raise DocumentValidationError("Invalid filename.")

    # Strip any directory components (Windows or POSIX)
    name = Path(filename.replace("\\", "/")).name.strip()
    if not name or name in {".", ".."}:
        raise DocumentValidationError(f"Unsafe filename: '{filename}'.")

    # Replace potentially dangerous characters while keeping extension and readability
    sanitized = re.sub(r"[^A-Za-z0-9._\- ]+", "_", name)
    return sanitized


def normalize_file_type(filename: str) -> str:
    """Validate extension and return canonical file type ('pdf', 'docx', 'txt', 'md')."""
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise DocumentValidationError(
            f"Unsupported file extension '{ext}'. Allowed: {sorted(ALLOWED_EXTENSIONS)}."
        )
    if ext == ".markdown":
        return "md"
    return ext.lstrip(".")


def compute_content_hash(content: bytes) -> str:
    """Return deterministic SHA-256 hex digest of document bytes."""
    return hashlib.sha256(content).hexdigest()


def build_doc_id(filename: str, content_hash: str) -> str:
    """Build a deterministic, URL/Chroma-safe document identifier."""
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(filename).stem).strip("_") or "doc"
    return f"{stem[:40]}_{content_hash[:12]}"


def validate_document_bytes(
    filename: str,
    content: bytes,
    max_size_bytes: int = DEFAULT_MAX_FILE_SIZE_BYTES,
) -> tuple[str, str, str]:
    """Validate raw document bytes and return (safe_filename, file_type, content_hash)."""
    safe_name = sanitize_filename(filename)
    file_type = normalize_file_type(safe_name)

    if not content:
        raise DocumentValidationError(f"Document '{safe_name}' is empty.")
    if len(content) > max_size_bytes:
        raise DocumentValidationError(
            f"Document '{safe_name}' exceeds maximum allowed size of {max_size_bytes} bytes."
        )

    if file_type == "pdf":
        # PDF header can appear within first 1024 bytes per PDF spec
        if b"%PDF-" not in content[:1024]:
            raise DocumentValidationError(
                f"File '{safe_name}' does not have a valid PDF header."
            )
    elif file_type == "docx":
        if not content.startswith(b"PK"):
            raise DocumentValidationError(
                f"File '{safe_name}' is not a valid DOCX (ZIP) archive."
            )
        try:
            with zipfile.ZipFile(BytesIO(content)) as zf:
                names = set(zf.namelist())
                if "word/document.xml" not in names:
                    raise DocumentValidationError(
                        f"File '{safe_name}' is missing word/document.xml."
                    )
                # Guard against zip bombs (total uncompressed > 10x max_size_bytes)
                total_uncompressed = sum(info.file_size for info in zf.infolist())
                if total_uncompressed > max_size_bytes * 10:
                    raise DocumentValidationError(
                        f"DOCX '{safe_name}' uncompressed size exceeds safety limit."
                    )
        except zipfile.BadZipFile as exc:
            raise DocumentValidationError(
                f"File '{safe_name}' is a corrupted DOCX archive."
            ) from exc
    elif file_type in {"txt", "md"}:
        if b"\x00" in content:
            raise DocumentValidationError(
                f"Text document '{safe_name}' contains binary null bytes."
            )

    return safe_name, file_type, compute_content_hash(content)
