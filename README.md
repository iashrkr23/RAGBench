# RAGBench — RAG Evaluation & Optimization Framework

**RAGBench** is a modular, experiment-driven Retrieval-Augmented Generation (RAG) benchmarking and optimization platform. It enables quantitative, side-by-side comparison of chunking, retrieval, and reranking strategies across a multi-format document corpus (`PDF`, `DOCX`, `TXT`, `Markdown`) using reproducible configurations, deterministic information-retrieval metrics, optional RAGAS generation metrics, a Streamlit experimentation dashboard, and automated GitHub Actions quality gates.

---

## Architecture Overview

```mermaid
flowchart LR
    Docs["Documents (PDF, DOCX, TXT, MD)"] --> Ingest["Ingestion & Safety Validation"]
    Ingest --> Extract["Text & Page/Section Extraction"]
    Extract --> Chunk["Chunking (Recursive Fixed / Semantic)"]
    Chunk --> Embed["Embeddings (all-MiniLM-L6-v2)"]
    Embed --> VDB["Vector Store (ChromaDB)"]
    Chunk --> BM25["BM25Okapi Lexical Index"]

    Query["User / Benchmark Query"] --> Retrieve["Retrieval (Dense Top-K / Hybrid RRF)"]
    VDB --> Retrieve
    BM25 --> Retrieve
    Retrieve --> Rerank["Cross-Encoder Reranker (Config D)"]
    Rerank --> Context["Prompt Builder + Provenance Citations"]
    Context --> LLM["Gemini API (or Offline Extractive Mode)"]
    LLM --> Answer["Cited Answer + Telemetry"]

    Retrieve --> Eval["Evaluation Engine (P@K, R@K, MRR, NDCG, Latency)"]
    Answer --> Eval
    Eval --> RAGAS["Optional RAGAS Judge (Faithfulness, Relevancy, Context P/R)"]
    Eval --> UI["Streamlit Dashboard (Playground / Lab / History)"]
    Eval --> CI["GitHub Actions Quality & Regression Gate"]
```

---

## Four Experimental RAG Configurations

All four pipelines run against the exact same corpus, benchmark questions, and evaluation procedure:

| Config | Strategy ID | Chunking | Retrieval | Reranking | Purpose |
| --- | --- | --- | --- | --- | --- |
| **A. Baseline RAG** | `baseline` | Recursive fixed-size (`512` chars, `64` overlap) | Dense Cosine Top-K | None | Reference baseline |
| **B. Semantic RAG** | `semantic` | Sentence-similarity topic boundaries (`0.75` threshold) | Dense Cosine Top-K | None | Measure impact of topic-coherent chunks |
| **C. Hybrid RAG** | `hybrid` | Recursive fixed-size | Dense + BM25 via weighted RRF (`k=60`) | None | Combine semantic similarity with exact lexical matching |
| **D. Hybrid + Rerank** | `hybrid_rerank` | Recursive fixed-size | Hybrid RRF (`candidate_k=20`) | `cross-encoder/ms-marco-MiniLM-L-6-v2` Top-K | High-precision joint query-passage scoring |

All hyperparameters (`chunk_size`, `chunk_overlap`, `semantic_similarity_threshold`, `top_k`, `candidate_k`, `rrf_k`, `dense_weight`, `bm25_weight`, `rerank_top_k`) are configurable via [`configs/default.yaml`](configs/default.yaml), CLI arguments, or the Streamlit sidebar.

---

## Benchmark Corpus & Evaluation Methodology

### Corpus & Ground-Truth Dataset
- **Multi-format corpus** (`benchmarks/corpus/`): 6 technical and policy documents spanning **Markdown** (`01_heliosdb_architecture.md`, `03_incident_postmortems.md`), **TXT** (`02_api_sla_and_pricing.txt`, `04_security_and_compliance.txt`), **DOCX** (`05_sdk_migration_guide.docx`), and **PDF** (`06_annual_reliability_report.pdf`).
- **55 manually verified questions** (`benchmarks/datasets/ragbench_benchmark_v1.json`) across 5 categories:
  - `direct_factual` (14 questions)
  - `semantic_paraphrase` (12 questions)
  - `multi_document` (10 questions requiring evidence from 2 distinct documents)
  - `numerical_date` (12 questions targeting dates, SLA thresholds, error codes, and pricing)
  - `unanswerable` (7 plausible questions absent from the corpus)

### Fair Cross-Chunker Evaluation
Because fixed-size chunking (`baseline`) and semantic chunking (`semantic`) produce different chunk boundaries and IDs, ground-truth relevance is evaluated via **chunk-agnostic evidence spans** `(filename, page_number, evidence)` rather than hardcoded chunk IDs. A unit test (`tests/test_evaluation.py`) verifies on every test run that 100% of ground-truth evidence spans exist in the extracted corpus.

### Metrics Separation
- **Retrieval Metrics** (deterministic, zero LLM cost, computed on all 48 answerable questions):
  - `Precision@K`, `Recall@K`, `Mean Reciprocal Rank (MRR)`, `NDCG@K` (for `K ∈ {1, 3, 5}`).
- **Generation Metrics** (optional, requires `GEMINI_API_KEY`; never fabricated — reported as `N/A` when skipped):
  - `Faithfulness`, `Answer Relevancy`, `Context Precision`, `Context Recall` via **RAGAS**, plus `Unanswerable Abstention Rate`.
- **Operational Metrics**:
  - `indexing_latency_ms`, `chunk_count`, `mean_retrieval_latency_ms`, `p95_retrieval_latency_ms`, `mean_rerank_latency_ms`, `mean_generation_latency_ms`, `total_tokens`, and `estimated_cost_usd`.

---

## Actual Observed Benchmark Results

Measured locally on `benchmarks/datasets/ragbench_benchmark_v1.json` (55 questions, 48 answerable) using `sentence-transformers/all-MiniLM-L6-v2` and `cross-encoder/ms-marco-MiniLM-L-6-v2` (`top_k=5`, `candidate_k=20`, `rrf_k=60`, CPU inference after model warmup):

| Configuration | Chunks | Precision@5 | Recall@5 | MRR | NDCG@5 | Mean Retrieval (ms) | Mean Rerank (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **A. Baseline RAG** | 33 | 0.2333 | 0.8854 | 0.6993 | 0.7267 | 51.58 | 0.00 |
| **B. Semantic RAG** | 56 | 0.2292 | 0.9375 | 0.7872 | 0.8093 | 37.19 | 0.00 |
| **C. Hybrid RAG (RRF)** | 33 | **0.2583** | **0.9688** | 0.7906 | 0.8220 | 41.47 | 0.00 |
| **D. Hybrid + Rerank** | 33 | 0.2542 | 0.9583 | **0.9271** | **0.9134** | 29.37 | 966.30 |

### Category Breakdown (`NDCG@5` / `MRR`)

| Category | A. Baseline | B. Semantic | C. Hybrid (RRF) | D. Hybrid + Rerank |
| --- | --- | --- | --- | --- |
| `direct_factual` | 0.7638 / 0.7083 | 0.8271 / 0.7702 | 0.8138 / 0.7738 | **0.8879 / 0.8750** |
| `semantic_paraphrase` | 0.6733 / 0.6208 | 0.7718 / 0.7222 | 0.7535 / 0.6694 | **0.9526 / 0.9375** |
| `multi_document` | 0.6981 / 0.7167 | 0.7260 / 0.7500 | **0.8717** / 0.8833 | 0.8368 / **0.9000** |
| `numerical_date` | 0.7609 / 0.7528 | 0.8953 / 0.9028 | 0.8588 / 0.8542 | **0.9678 / 1.0000** |

**Key Takeaways:**
- **Semantic chunking (B)** improved `Recall@5` by `+5.21 pp` and `MRR` by `+8.78 pp` over fixed chunking (A) by preserving coherent paragraph/topic units.
- **Hybrid RRF (C)** achieved the highest overall `Recall@5` (`0.9688`) and multi-document `NDCG@5` (`0.8717`), combining dense semantics with exact lexical hits on error codes and identifiers.
- **Cross-Encoder Reranking (D)** delivered the largest ranking gain—lifting `MRR` from `0.6993` to **`0.9271`** (`+22.78 pp`) and `NDCG@5` from `0.7267` to **`0.9134`** (`+18.66 pp`)—at the cost of ~`966 ms` CPU reranking latency per query.

---

## Project Structure

```text
ragbench/
├── .github/workflows/ci.yml          # Automated pytest + deterministic quality/regression gate
├── benchmarks/
│   ├── build_corpus_docs.py          # Deterministic generator for DOCX/PDF corpus fixtures
│   ├── corpus/                       # 6 multi-format documents (MD, TXT, DOCX, PDF)
│   ├── datasets/ragbench_benchmark_v1.json  # 55 ground-truth questions across 5 categories
│   └── results/                      # Persisted JSON runs, CSV exports, and gate reports
├── configs/default.yaml              # Default chunking, retrieval, reranking, and gate thresholds
├── src/ragbench/
│   ├── core/                         # Config loader, logging, shared domain dataclasses
│   ├── ingestion/                    # File/bytes validation, sanitization, DocumentLoader
│   ├── extraction/                   # Format extractors (pypdf, python-docx, TXT, MD)
│   ├── chunking/                     # RecursiveChunker & SemanticChunker
│   ├── embeddings/                   # SentenceTransformerEmbedder
│   ├── vectorstore/                  # ChromaVectorStore (persistent & in-memory)
│   ├── retrieval/                    # DenseRetriever, BM25Retriever, HybridRRFRetriever
│   ├── reranking/                    # CrossEncoderReranker
│   ├── generation/                   # GeminiGenerator (with explicit offline extractive fallback)
│   ├── pipeline/                     # Configurable RAGPipeline orchestrating A–D
│   ├── evaluation/                   # Dataset loader, IR metrics, RAGAS wrapper, runner, gates
│   ├── ui/                           # Streamlit dashboard (app.py, charts.py)
│   └── cli.py                        # CLI benchmark & quality gate entrypoint
├── tests/                            # Unit & integration test suite (32 tests)
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
└── requirements.txt
```

---

## Setup & Usage

### 1. Local Installation

```powershell
cd C:\Users\kadam\.gemini\antigravity\scratch\ragbench
python -m pip install -r requirements.txt
python -m pip install -e ".[dev]" --no-build-isolation --no-deps
```

Optional (only required for live Gemini answer synthesis and RAGAS LLM evaluation):
```powershell
Copy-Item .env.example .env
# Edit .env and set GEMINI_API_KEY=...
```

### 2. Run Tests

```powershell
python -m pytest
```

### 3. Launch the Streamlit Dashboard

```powershell
python -m streamlit run src/ragbench/ui/app.py
```

The dashboard provides three tabs:
1. **RAG Playground**: Upload documents or load the benchmark corpus, select A/B/C/D, tune hyperparameters, inspect citations, component scores, latency, and token/cost telemetry.
2. **Experiment Lab**: Run controlled benchmarks across A–D, inspect metric/latency charts, category winners, and per-question results.
3. **Evaluation Dashboard**: View persisted run history, compare runs for regressions, run quality gates, and export JSON/CSV reports.

### 4. Run Deterministic CLI Benchmark & Quality Gate

```powershell
python -m ragbench.cli `
  --strategies baseline semantic hybrid hybrid_rerank `
  --gate-strategy hybrid_rerank `
  --enforce-gates
```

### 5. Docker Execution

```bash
docker compose up --build
```
Then open `http://localhost:8501`.

---

## Security & Reproducibility Practices

- **Credential Hygiene**: `GEMINI_API_KEY` is read strictly from environment variables / `.env` (gitignored); placeholder keys are ignored and secrets are never logged or serialized into experiment artifacts.
- **Safe Document Handling**: Uploads enforce extension allowlists (`.pdf`, `.docx`, `.txt`, `.md`), filename traversal sanitization, maximum size limits, PDF magic-header checks, DOCX zip-bomb/structure checks, and null-byte rejection.
- **Reproducible Runs**: Every persisted experiment JSON records `dataset_version`, `corpus_hash`, `embedding_model`, `reranker_model`, `llm_model`, and `pipeline_settings` fingerprint.
