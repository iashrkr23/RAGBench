"""Generate the DOCX and PDF benchmark corpus documents deterministically."""

from __future__ import annotations

from pathlib import Path
import textwrap

from docx import Document as DocxDocument

CORPUS_DIR = Path(__file__).resolve().parent / "corpus"


def build_docx_guide(output_path: Path) -> None:
    """Create 05_sdk_migration_guide.docx with headings, page break, and config table."""
    doc = DocxDocument()
    doc.core_properties.title = "HeliosDB Python SDK v2 to v3 Migration Guide"
    doc.core_properties.author = "Meridian Cloud Engineering"

    doc.add_heading("HeliosDB Python SDK Migration Guide (v2.x to v3.0)", level=1)
    doc.add_paragraph(
        "Release Date: May 12, 2025. HeliosDB Python SDK v3.0 replaces the legacy "
        "synchronous REST wrapper from v2.x with a unified gRPC and HTTP/2 client."
    )
    doc.add_paragraph(
        "Breaking Client Changes: The v2 class `HeliosLegacyClient` has been removed "
        "and replaced by `HeliosClient`. Connection initialization now requires an "
        "explicit `region` parameter (for example, `us-east-1` or `eu-central-1`) instead "
        "of inferring the endpoint from legacy environment variable `HELIOS_OLD_HOST`."
    )
    doc.add_paragraph(
        "Deprecated Query Method: Calls to `client.search_vectors()` must be migrated "
        "to `client.query()`. In SDK v3.0, `client.query()` introduces native `hybrid_weights` "
        "and `rerank=True` flags directly in the request payload."
    )

    doc.add_page_break()

    doc.add_heading("SDK Configuration Defaults and Timeouts", level=1)
    doc.add_paragraph(
        "The table below compares key default parameters between SDK v2.x and SDK v3.0. "
        "Organizations still running SDK v2.8 will receive security patches until "
        "December 31, 2025, after which v2.x reaches End of Support."
    )

    table = doc.add_table(rows=5, cols=3)
    headers = ["Parameter", "SDK v2.x Default", "SDK v3.0 Default"]
    rows_data = [
        ["Transport Protocol", "HTTP/1.1 REST", "gRPC + HTTP/2 Multiplexed"],
        ["Request Timeout", "30 seconds", "10 seconds"],
        ["Max Retry Attempts", "2 retries", "4 retries (exponential backoff)"],
        ["Default Top-K", "10 results", "5 results"],
    ]
    for col_idx, header in enumerate(headers):
        table.cell(0, col_idx).text = header
    for row_idx, row_vals in enumerate(rows_data, start=1):
        for col_idx, val in enumerate(row_vals):
            table.cell(row_idx, col_idx).text = val

    doc.add_paragraph(
        "Batch Ingestion Limit: SDK v3.0 enforces a client-side chunking cap of "
        "500 documents per `upsert_batch()` call to avoid triggering server-side "
        "`ERR-413-BATCH` rejections on Growth Tier clusters."
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(output_path)


def build_quantization_docx(output_path: Path) -> None:
    """Create 11_gpu_acceleration_and_quantization.docx covering quantization and batching."""
    doc = DocxDocument()
    doc.core_properties.title = "HeliosDB GPU Acceleration and Vector Quantization Guide"
    doc.core_properties.author = "Meridian Systems Engineering"

    doc.add_heading("Vector Quantization Modes in HeliosDB", level=1)
    doc.add_paragraph(
        "Published: October 2, 2025. HeliosDB supports three quantization modes to balance "
        "RAM consumption and retrieval recall@5: FP32 (uncompressed), SQ8 (8-bit scalar quantization), "
        "PQ8 (product quantization), and upcoming Binary Quantization (BQ) in v4.0."
    )
    doc.add_paragraph(
        "SQ8 reduces memory usage by 75% (from 4 bytes to 1 byte per dimension) while keeping "
        "recall@10 within 0.4% of FP32. When oversampling factor 3x is enabled with rescoring, "
        "SQ8 recovers 99.8% of FP32 NDCG@5."
    )

    doc.add_page_break()

    doc.add_heading("CPU vs GPU Inference and Batch Tuning", level=1)
    doc.add_paragraph(
        "Cross-Encoder reranking and embedding generation scale substantially with batching "
        "and GPU acceleration. On an NVIDIA L4 GPU with FP16 enabled, Cross-Encoder reranking "
        "for 20 candidates takes 8.4 ms (batch_size=32) compared to 64.0 ms on an 8-vCPU host."
    )

    table = doc.add_table(rows=4, cols=4)
    headers = ["Hardware Profile", "Rerank Batch Size", "P50 Rerank (20 cands)", "P99 Rerank (20 cands)"]
    rows_data = [
        ["8-vCPU (FP32)", "8", "112.0 ms", "218.0 ms"],
        ["8-vCPU (FP32)", "32", "64.0 ms", "142.0 ms"],
        ["NVIDIA L4 GPU (FP16)", "32", "8.4 ms", "16.5 ms"],
    ]
    for col_idx, header in enumerate(headers):
        table.cell(0, col_idx).text = header
    for row_idx, row_vals in enumerate(rows_data, start=1):
        for col_idx, val in enumerate(row_vals):
            table.cell(row_idx, col_idx).text = val

    doc.add_paragraph(
        "Candidate-K Tuning Rule: Increasing reranker candidate_k beyond 25 raises P99 CPU latency "
        "above 180 ms while yielding less than +0.5% NDCG@5 improvement on collections under 1 million chunks."
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(output_path)


def build_pdf_report(output_path: Path) -> None:
    """Create 06_annual_reliability_report.pdf with 3 structured pages."""
    pages = [
        (
            "MERIDIAN CLOUD ANNUAL RELIABILITY & BENCHMARK REPORT 2025\n"
            "Page 1 — Executive Summary & Availability Performance\n\n"
            "Published: November 20, 2025 | Author: Meridian SRE Team\n\n"
            "Across fiscal year 2025, Enterprise Dedicated HeliosDB clusters achieved "
            "99.994% aggregate uptime across 14 global regions, exceeding the 99.99% "
            "contractual SLA target. Growth Tier clusters recorded 99.93% aggregate "
            "uptime across the same 12-month window.\n\n"
            "Quarterly Availability Breakdown (Enterprise Dedicated):\n"
            "- Q1 2025: 99.991% uptime (impacted by January 18 EU-Central compaction spike)\n"
            "- Q2 2025: 99.996% uptime (zero SEV-1 or SEV-2 outages)\n"
            "- Q3 2025: 99.993% uptime (August 22 burst limiter incident)\n"
            "- Q4 2025 (through Nov 15): 99.998% uptime\n\n"
            "Total indexed corpus volume grew from 18.4 billion vectors in January 2025 "
            "to 47.2 billion vectors in November 2025, representing a 156% year-over-year increase."
        ),
        (
            "Page 2 — Retrieval Latency & Reranking Benchmarks\n\n"
            "Internal production telemetry across 10-million-vector collections using "
            "384-dimensional embeddings shows the following P50 and P99 end-to-end latencies:\n"
            "- Dense Vector Top-5 Search: P50 = 11.4 ms, P99 = 38.2 ms\n"
            "- Hybrid Search (Dense + BM25F with RRF k=60): P50 = 16.8 ms, P99 = 49.5 ms\n"
            "- Hybrid + Cross-Encoder Reranking (Top-20 candidates -> Top-5): P50 = 64.0 ms, P99 = 142.0 ms\n\n"
            "Enabling Cross-Encoder reranking (`ms-marco-MiniLM-L-6-v2`) improved internal "
            "NDCG@5 accuracy from 0.742 (dense baseline) to 0.861 (+16.0% relative gain) "
            "while adding roughly 47 ms to median query latency.\n\n"
            "Mean Time To Recovery (MTTR) across all SEV-2 incidents dropped from "
            "34 minutes in 2024 to 21 minutes in 2025 following automated shard failover."
        ),
        (
            "Page 3 — Infrastructure Expansion & 2026 Roadmap\n\n"
            "Regional Expansion Dates in 2025:\n"
            "- `ap-northeast-1` (Tokyo) launched on February 10, 2025.\n"
            "- `ca-central-1` (Montreal) launched on July 14, 2025.\n"
            "- `sa-east-1` (Sao Paulo) is scheduled for Q1 2026 beta availability.\n\n"
            "Cost Optimization Milestone: Migrating cold vector snapshots to tiered object "
            "storage saved $412,000 in annual infrastructure spend during FY2025. "
            "In Q2 2026, HeliosDB v4.0 will introduce native binary quantization (BQ) "
            "targeting a 32x memory reduction for 1536-dimensional embeddings."
        ),
    ]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    pdf_bytes = _render_text_pages_pdf(
        pages=pages,
        title="Meridian Cloud Annual Reliability & Benchmark Report 2025",
        author="Meridian SRE Team",
    )
    output_path.write_bytes(pdf_bytes)


def build_audit_pdf(output_path: Path) -> None:
    """Create 12_quarterly_compliance_audit_2025.pdf with 2 structured pages."""
    pages = [
        (
            "MERIDIAN CLOUD QUARTERLY COMPLIANCE & PENETRATION AUDIT 2025\n"
            "Page 1 - Security Testing & Key Rotation Verification\n\n"
            "Audit Period: January 1, 2025 - December 10, 2025 | Auditor: Verisec Assurance LLP\n\n"
            "External penetration testing conducted on July 21-25, 2025 identified 0 critical "
            "and 0 high-severity vulnerabilities, plus 2 low-severity informational findings "
            "resolved within 48 hours.\n\n"
            "Automated KMS Key Rotation Verification:\n"
            "- Q1-Q4 2025 KMS rotation compliance rate: 100% (all 14 regions rotated within 90-day policy).\n"
            "- TLS Gateway Audit: 0 production gateways accepted TLS 1.1 or TLS 1.2 connections.\n"
            "- RBAC Policy Check: 1,420 service account tokens inspected; max TTL verified at 24 hours "
            "for standard tokens and 7 days for mTLS workload identities."
        ),
        (
            "Page 2 - GDPR Article 17 & Sub-Processor Attestation\n\n"
            "During FY2025, Meridian Cloud processed 318 formal GDPR Article 17 erasure requests. "
            "Median end-to-end completion time was 19.4 hours and maximum completion time was "
            "54.2 hours, well inside the 72-hour SLA commitment.\n\n"
            "Approved Infrastructure Sub-Processors:\n"
            "- Amazon Web Services (AWS): IaaS compute and S3 cold snapshot storage (US & EEA regions).\n"
            "- Cloudflare Inc.: Edge WAF and DDoS mitigation (metadata headers only; no vector payloads).\n"
            "- Datadog Inc.: Operational telemetry aggregation (PII-scrubbed metric streams only)."
        ),
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pdf_bytes = _render_text_pages_pdf(
        pages=pages,
        title="Meridian Cloud Quarterly Compliance & Penetration Audit 2025",
        author="Verisec Assurance LLP",
    )
    output_path.write_bytes(pdf_bytes)


def _escape_pdf_literal(text: str) -> str:
    ascii_text = text.replace("—", "-").encode("latin-1", errors="replace").decode("latin-1")
    return ascii_text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _render_text_pages_pdf(pages: list[str], title: str, author: str) -> bytes:
    """Render multi-page text into a valid PDF 1.4 document using only stdlib."""
    objects: list[bytes] = []
    page_obj_ids = [5 + i * 2 for i in range(len(pages))]
    kids_str = " ".join(f"{pid} 0 R" for pid in page_obj_ids)

    objects.append(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")
    objects.append(
        f"2 0 obj\n<< /Type /Pages /Kids [{kids_str}] /Count {len(pages)} >>\nendobj\n".encode(
            "ascii"
        )
    )
    objects.append(
        b"3 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n"
    )
    objects.append(
        f"4 0 obj\n<< /Title ({_escape_pdf_literal(title)}) /Author ({_escape_pdf_literal(author)}) >>\nendobj\n".encode(
            "latin-1"
        )
    )

    for idx, page_text in enumerate(pages):
        page_id = 5 + idx * 2
        content_id = page_id + 1
        wrapped_lines: list[str] = []
        for raw_line in page_text.splitlines():
            if not raw_line.strip():
                wrapped_lines.append("")
            else:
                wrapped_lines.extend(textwrap.wrap(raw_line, width=82))

        commands = ["BT", "/F1 11 Tf", "54 740 Td", "14 TL"]
        for line in wrapped_lines:
            commands.append(f"({_escape_pdf_literal(line)}) Tj T*")
        commands.append("ET")
        stream_bytes = ("\n".join(commands) + "\n").encode("latin-1", errors="replace")

        objects.append(
            (
                f"{page_id} 0 obj\n"
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_id} 0 R >>\n"
                f"endobj\n"
            ).encode("ascii")
        )
        objects.append(
            (f"{content_id} 0 obj\n<< /Length {len(stream_bytes)} >>\nstream\n").encode(
                "ascii"
            )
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


if __name__ == "__main__":
    build_docx_guide(CORPUS_DIR / "05_sdk_migration_guide.docx")
    build_pdf_report(CORPUS_DIR / "06_annual_reliability_report.pdf")
    build_quantization_docx(CORPUS_DIR / "11_gpu_acceleration_and_quantization.docx")
    build_audit_pdf(CORPUS_DIR / "12_quarterly_compliance_audit_2025.pdf")
    print("Generated DOCX and PDF benchmark corpus files successfully.")
