"""Generate the DOCX and PDF benchmark corpus documents deterministically."""

from __future__ import annotations

from pathlib import Path

import fitz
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

    pdf = fitz.open()
    for page_text in pages:
        page = pdf.new_page()
        rect = fitz.Rect(54, 54, 540, 760)
        page.insert_textbox(rect, page_text, fontsize=11, fontname="helv")
    pdf.set_metadata(
        {
            "title": "Meridian Cloud Annual Reliability & Benchmark Report 2025",
            "author": "Meridian SRE Team",
        }
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pdf.save(output_path)
    pdf.close()


if __name__ == "__main__":
    build_docx_guide(CORPUS_DIR / "05_sdk_migration_guide.docx")
    build_pdf_report(CORPUS_DIR / "06_annual_reliability_report.pdf")
    print("Generated DOCX and PDF benchmark corpus files successfully.")
