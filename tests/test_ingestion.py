"""Unit and integration tests for document validation, extraction, and loading."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import pytest
from docx import Document as DocxDocument

from ragbench.ingestion import (
    DocumentLoader,
    DocumentValidationError,
    sanitize_filename,
)


def _escape_pdf_text(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _make_pdf_bytes(pages_text: list[str]) -> bytes:
    """Build a valid minimal multi-page PDF 1.4 byte stream without external PDF writers."""
    objects: list[bytes] = []
    # 1: Catalog, 2: Pages, 3: Font, 4: Info
    page_obj_ids = [5 + i * 2 for i in range(len(pages_text))]
    kids_str = " ".join(f"{pid} 0 R" for pid in page_obj_ids)

    objects.append(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")
    objects.append(
        f"2 0 obj\n<< /Type /Pages /Kids [{kids_str}] /Count {len(pages_text)} >>\nendobj\n".encode(
            "ascii"
        )
    )
    objects.append(
        b"3 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n"
    )
    objects.append(
        b"4 0 obj\n<< /Title (Test PDF Spec) /Author (RAGBench) >>\nendobj\n"
    )

    for idx, text in enumerate(pages_text):
        page_id = 5 + idx * 2
        content_id = page_id + 1
        stream_str = f"BT\n/F1 12 Tf\n72 720 Td\n({_escape_pdf_text(text)}) Tj\nET\n"
        stream_bytes = stream_str.encode("latin-1", errors="replace")
        objects.append(
            (
                f"{page_id} 0 obj\n"
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_id} 0 R >>\n"
                f"endobj\n"
            ).encode("ascii")
        )
        objects.append(
            (
                f"{content_id} 0 obj\n<< /Length {len(stream_bytes)} >>\nstream\n"
            ).encode("ascii")
            + stream_bytes
            + b"endstream\nendobj\n"
        )

    out = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(out))
        out.extend(obj)

    xref_pos = len(out)
    out.extend(f"xref\n0 {len(offsets)}\n".encode("ascii"))
    out.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    out.extend(
        (
            f"trailer\n<< /Size {len(offsets)} /Root 1 0 R /Info 4 0 R >>\n"
            f"startxref\n{xref_pos}\n%%EOF\n"
        ).encode("ascii")
    )
    return bytes(out)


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
