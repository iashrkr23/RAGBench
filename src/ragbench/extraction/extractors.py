"""Format-specific text and metadata extractors for PDF, DOCX, TXT, and Markdown."""

from __future__ import annotations

import re
from io import BytesIO
from pathlib import Path
from typing import Any

from docx import Document as DocxDocument
from pypdf import PdfReader

from ragbench.core.logging_config import get_logger
from ragbench.core.models import DocumentPage

logger = get_logger(__name__)

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_MULTI_BLANK_LINES_RE = re.compile(r"\n{3,}")
_TRAILING_SPACES_RE = re.compile(r"[ \t]+\n")


def clean_extracted_text(text: str) -> str:
    """Normalize whitespace and strip unsafe control characters while preserving structure."""
    if not text:
        return ""
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = _CONTROL_CHARS_RE.sub("", cleaned)
    cleaned = _TRAILING_SPACES_RE.sub("\n", cleaned)
    cleaned = _MULTI_BLANK_LINES_RE.sub("\n\n", cleaned)
    return cleaned.strip()


def _decode_text_bytes(content: bytes) -> str:
    """Decode UTF-8 (with BOM handling) and fall back to cp1252/latin-1."""
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return content.decode(encoding)
        except UnicodeDecodeError:
            continue
    return content.decode("utf-8", errors="replace")


def extract_pdf_pages(
    content: bytes,
    doc_id: str,
    filename: str,
) -> tuple[list[DocumentPage], dict[str, Any]]:
    """Extract per-page text and document metadata from a PDF byte stream."""
    reader = PdfReader(BytesIO(content))
    doc_meta: dict[str, Any] = {}
    if reader.metadata:
        for key in ("/Title", "/Author", "/Subject"):
            val = reader.metadata.get(key)
            if val:
                doc_meta[key.lstrip("/").lower()] = str(val).strip()

    pages: list[DocumentPage] = []
    for idx, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text() or ""
        cleaned = clean_extracted_text(raw_text)
        if not cleaned:
            continue
        pages.append(
            DocumentPage(
                doc_id=doc_id,
                filename=filename,
                file_type="pdf",
                page_number=idx,
                text=cleaned,
                metadata={
                    "source": filename,
                    "page_number": idx,
                    "char_count": len(cleaned),
                },
            )
        )
    return pages, doc_meta


def extract_docx_pages(
    content: bytes,
    doc_id: str,
    filename: str,
) -> tuple[list[DocumentPage], dict[str, Any]]:
    """Extract paragraphs and tables from a DOCX file, honoring explicit page breaks."""
    doc = DocxDocument(BytesIO(content))
    doc_meta: dict[str, Any] = {}
    if doc.core_properties.title:
        doc_meta["title"] = doc.core_properties.title.strip()
    if doc.core_properties.author:
        doc_meta["author"] = doc.core_properties.author.strip()

    pages_buffer: list[list[str]] = [[]]
    current_section = ""
    page_sections: list[str] = [""]

    for paragraph in doc.paragraphs:
        text = paragraph.text.strip()
        style_name = (paragraph.style.name or "").lower() if paragraph.style else ""
        if style_name.startswith("heading") and text:
            current_section = text
            if not page_sections[-1]:
                page_sections[-1] = current_section

        if text:
            pages_buffer[-1].append(text)

        # Check for explicit page break elements inside paragraph XML
        has_page_break = any(
            br.get("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}type") == "page"
            for br in paragraph._element.findall(
                ".//{http://schemas.openxmlformats.org/wordprocessingml/2006/main}br"
            )
        )
        if has_page_break:
            pages_buffer.append([])
            page_sections.append("")

    # Include table contents on the last page if present
    table_lines: list[str] = []
    for table in doc.tables:
        for row in table.rows:
            cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
            if any(cells):
                table_lines.append(" | ".join(cells))
    if table_lines:
        pages_buffer[-1].append("\n".join(table_lines))

    pages: list[DocumentPage] = []
    for idx, lines in enumerate(pages_buffer, start=1):
        cleaned = clean_extracted_text("\n\n".join(lines))
        if not cleaned:
            continue
        section = page_sections[idx - 1] if idx - 1 < len(page_sections) else ""
        meta: dict[str, Any] = {
            "source": filename,
            "page_number": idx,
            "char_count": len(cleaned),
        }
        if section:
            meta["section"] = section
        pages.append(
            DocumentPage(
                doc_id=doc_id,
                filename=filename,
                file_type="docx",
                page_number=idx,
                text=cleaned,
                metadata=meta,
            )
        )
    return pages, doc_meta


def extract_text_pages(
    content: bytes,
    doc_id: str,
    filename: str,
    file_type: str,
) -> tuple[list[DocumentPage], dict[str, Any]]:
    """Extract text from TXT or Markdown files, preserving heading metadata for MD."""
    raw = _decode_text_bytes(content)
    cleaned = clean_extracted_text(raw)
    doc_meta: dict[str, Any] = {}
    if not cleaned:
        return [], doc_meta

    if file_type == "md":
        headings = re.findall(r"^#{1,3}\s+(.+)$", cleaned, flags=re.MULTILINE)
        if headings:
            doc_meta["title"] = headings[0].strip()
            doc_meta["headings"] = headings[:10]

    page_meta: dict[str, Any] = {
        "source": filename,
        "page_number": 1,
        "char_count": len(cleaned),
    }
    if "title" in doc_meta:
        page_meta["section"] = doc_meta["title"]

    return [
        DocumentPage(
            doc_id=doc_id,
            filename=filename,
            file_type=file_type,
            page_number=1,
            text=cleaned,
            metadata=page_meta,
        )
    ], doc_meta


def extract_document_pages(
    content: bytes,
    doc_id: str,
    filename: str,
    file_type: str,
) -> tuple[list[DocumentPage], dict[str, Any]]:
    """Dispatch extraction by canonical file_type."""
    if file_type == "pdf":
        return extract_pdf_pages(content, doc_id=doc_id, filename=filename)
    if file_type == "docx":
        return extract_docx_pages(content, doc_id=doc_id, filename=filename)
    if file_type in {"txt", "md"}:
        return extract_text_pages(
            content, doc_id=doc_id, filename=filename, file_type=file_type
        )
    raise ValueError(f"Unsupported file_type for extraction: '{file_type}'.")


def infer_title(filename: str, doc_meta: dict[str, Any]) -> str:
    """Return document title from extracted metadata or filename stem."""
    title = str(doc_meta.get("title", "")).strip()
    return title or Path(filename).stem
