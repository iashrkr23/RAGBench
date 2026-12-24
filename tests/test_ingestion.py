"""Unit and integration tests for document validation, extraction, and loading."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import fitz  # PyMuPDF used solely to generate real test PDF fixtures
import pytest
from docx import Document as DocxDocument

from ragbench.ingestion import (
    DocumentLoader,
    DocumentValidationError,
    sanitize_filename,
)


def _make_pdf_bytes(pages_text: list[str]) -> bytes:
    pdf = fitz.open()
    for text in pages_text:
        page = pdf.new_page()
        page.insert_text((72, 72), text)
    pdf.set_metadata({"title": "Test PDF Spec", "author": "RAGBench"})
    data = pdf.tobytes()
    pdf.close()
    return data


def _make_docx_bytes() -> bytes:
    doc = DocxDocument()
    doc.core_properties.title = "Test DOCX Guide"
    doc.add_heading("Introduction", level=1)
    doc.add_paragraph("First page content about retrieval systems.")
    doc.add_page_break()
    doc.add_heading("Metrics", level=1)
    doc.add_paragraph("Second page content covering MRR and NDCG.")
    table = doc.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Metric"
    table.cell(0, 1).text = "Range"
    table.cell(1, 0).text = "MRR"
    table.cell(1, 1).text = "0 to 1"
    buf = BytesIO()
    doc.save(buf)
    return buf.getvalue()


def test_sanitize_filename_blocks_traversal() -> None:
    assert sanitize_filename("../../etc/passwd.txt") == "passwd.txt"
    assert sanitize_filename("C:\\Users\\test\\my report (1).pdf") == "my report _1_.pdf"
    with pytest.raises(DocumentValidationError):
        sanitize_filename("")
    with pytest.raises(DocumentValidationError):
        sanitize_filename("..")
    with pytest.raises(DocumentValidationError):
        sanitize_filename("bad\x00name.txt")


def test_load_txt_and_markdown(tmp_path: Path) -> None:
    txt_file = tmp_path / "notes.txt"
    txt_file.write_text("Line 1\r\nLine 2\x00\n\n\nLine 3", encoding="utf-8")

    # Raw text with null byte must be rejected by validator
    loader = DocumentLoader()
    with pytest.raises(DocumentValidationError, match="null bytes"):
        loader.load_file(txt_file)

    clean_txt = tmp_path / "clean.txt"
    clean_txt.write_text("Alpha policy.\n\nBeta rule.", encoding="utf-8")
    doc_txt = loader.load_file(clean_txt)
    assert doc_txt.file_type == "txt"
    assert doc_txt.page_count == 1
    assert "Alpha policy." in doc_txt.pages[0].text

    md_file = tmp_path / "guide.md"
    md_file.write_text("# Architecture\n\nDense retrieval uses embeddings.", encoding="utf-8")
    doc_md = loader.load_file(md_file)
    assert doc_md.file_type == "md"
    assert doc_md.metadata["title"] == "Architecture"
    assert doc_md.pages[0].metadata["section"] == "Architecture"


def test_load_pdf_preserves_pages_and_metadata(tmp_path: Path) -> None:
    pdf_bytes = _make_pdf_bytes(
        [
            "Page one covers vector indexing in ChromaDB.",
            "Page two covers BM25 lexical scoring.",
        ]
    )
    pdf_path = tmp_path / "sample.pdf"
    pdf_path.write_bytes(pdf_bytes)

    loader = DocumentLoader()
    doc = loader.load_file(pdf_path)

    assert doc.file_type == "pdf"
    assert doc.page_count == 2
    assert doc.pages[0].page_number == 1
    assert "ChromaDB" in doc.pages[0].text
    assert doc.pages[1].page_number == 2
    assert "BM25" in doc.pages[1].text
    assert doc.metadata["title"] == "Test PDF Spec"


def test_load_docx_preserves_sections_tables_and_page_breaks() -> None:
    docx_bytes = _make_docx_bytes()
    loader = DocumentLoader()
    doc = loader.load_bytes("spec.docx", docx_bytes)

    assert doc.file_type == "docx"
    assert doc.page_count == 2
    assert doc.pages[0].metadata["section"] == "Introduction"
    assert "First page content" in doc.pages[0].text
    assert doc.pages[1].metadata["section"] == "Metrics"
    assert "Metric | Range" in doc.pages[1].text


def test_rejects_invalid_extension_spoofed_pdf_and_oversized() -> None:
    loader = DocumentLoader(max_file_size_bytes=100)
    with pytest.raises(DocumentValidationError, match="Unsupported file extension"):
        loader.load_bytes("script.py", b"print('hi')")
    with pytest.raises(DocumentValidationError, match="valid PDF header"):
        loader.load_bytes("fake.pdf", b"not a pdf")
    with pytest.raises(DocumentValidationError, match="exceeds maximum"):
        loader.load_bytes("big.txt", b"a" * 101)
    with pytest.raises(DocumentValidationError, match="empty"):
        loader.load_bytes("empty.txt", b"")
