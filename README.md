# RAGBench — RAG Evaluation & Optimization Framework

**RAGBench** is a modular, experiment-driven Retrieval-Augmented Generation (RAG) benchmarking and optimization platform. It provides controlled, reproducible comparisons across chunking strategies, dense/lexical/hybrid retrieval, Cross-Encoder reranking, advanced retrieval techniques (HyDE, Multi-Query, Contextual Retrieval), adaptive query routing, statistical confidence intervals, ablation studies, a Streamlit experimentation dashboard, and automated GitHub Actions quality gates.

---

## Architecture Overview

```mermaid
flowchart LR
    Docs["Documents (PDF, DOCX, TXT, MD)"] --> Ingest["Ingestion & Safety Validation"]
    Ingest --> Extract["Text & Page/Section Extraction"]
    Extract --> Chunk["Chunking (Recursive Fixed / Semantic)"]
    Chunk --> Ctx["Optional Contextual Enrichment"]
    Ctx --> Embed["Embeddings (all-MiniLM-L6-v2, CPU/GPU + LRU Cache)"]
    Embed --> VDB["Vector Store (ChromaDB)"]
    Ctx --> BM25["BM25Okapi Lexical Index"]

    Query["User / Benchmark Query"] --> Router["Optional Adaptive Query Router"]
    Router --> Retrieve["Retrieval (Dense / BM25 / Hybrid RRF / HyDE / Multi-Query)"]
    VDB --> Retrieve
    BM25 --> Retrieve
    Retrieve --> Rerank["Batched Cross-Encoder Reranker (+ Score Cache)"]
    Rerank --> Context["Prompt Builder + Provenance Citations"]
    Context --> LLM["Gemini API (or Offline Extractive Mode)"]
    LLM --> Answer["Cited Answer + Telemetry"]

    Retrieve --> Eval["Evaluation Engine (P@K, R@K, MRR, NDCG, Bootstrap 95% CI, P50/P95/P99)"]
    Answer --> Eval
    Eval --> Ablation["Controlled Ablation Runner"]
    Eval --> RAGAS["Optional RAGAS Judge (Faithfulness, Relevancy, Context P/R)"]
    Eval --> UI["Streamlit Dashboard (Playground / Lab / Ablations / History)"]
    Eval --> CI["GitHub Actions Quality & Regression Gate"]
```

---

## Experimental Configurations & Modules

| Config | Strategy ID | Chunking | Retrieval | Reranking | Purpose |
| --- | --- | --- | --- | --- | --- |
| **A. Baseline RAG** | `baseline` | Recursive fixed (`512` chars, `64` overlap) | Dense Cosine Top-K | None | Reference dense baseline |
| **B. Semantic RAG** | `semantic` | Sentence-similarity topic boundaries (`0.75`) | Dense Cosine Top-K | None | Topic-coherent chunking impact |
| **C. Hybrid RAG** | `hybrid` | Recursive fixed | Dense + BM25 via weighted RRF (`k=60`) | None | Semantic + exact lexical fusion |
| **D. Hybrid + Rerank** | `hybrid_rerank` | Recursive fixed | Hybrid RRF (`candidate_k=20`) | `cross-encoder/ms-marco-MiniLM-L-6-v2` Top-K | High-precision joint scoring |
| **E. Adaptive Router** | `adaptive_router` | Recursive fixed | Rule-classified query routing | Selective (complex/conceptual queries only) | Accuracy-latency trade-off |

### Optional Advanced Retrieval Modules (`src/ragbench/retrieval/advanced.py`)
- **HyDE (`HyDERetriever`)**: Generates a hypothetical passage (via Gemini when configured, or deterministic domain-acronym expansion offline) and blends its embedding with the query vector (`blend_query_weight=0.35`).
- **Multi-Query (`MultiQueryRetriever`)**: Decomposes multi-clause/comparative queries into complementary sub-queries (via Gemini or deterministic clause/keyword splitting) and fuses ranked lists via multi-list RRF.
- **Contextual Retrieval (`ContextualChunkEnricher`)**: Prepends document title, filename, page, section heading, and lead-line context to each chunk before embedding and BM25 indexing while preserving verbatim chunk text for fair evidence matching.

---

## Benchmark Corpus & Datasets

### Multi-Format Corpus (`benchmarks/corpus/`, 12 Documents)
- **Markdown**: `01_heliosdb_architecture.md`, `03_incident_postmortems.md`, `07_backup_and_disaster_recovery.md`, `09_observability_and_telemetry.md`
- **Plain Text**: `02_api_sla_and_pricing.txt`, `04_security_and_compliance.txt`, `08_enterprise_billing_and_quotas.txt`, `10_v2_legacy_deprecation_notice.txt`
- **DOCX**: `05_sdk_migration_guide.docx`, `11_gpu_acceleration_and_quantization.docx`
- **PDF**: `06_annual_reliability_report.pdf` (3 pages), `12_quarterly_compliance_audit_2025.pdf` (2 pages)

### Versioned Ground-Truth Datasets (`benchmarks/datasets/`)
1. **`ragbench_benchmark_v1.json` (`v1.0.0`, 55 questions)**: Compact CI benchmark across `direct_factual` (14), `semantic_paraphrase` (12), `multi_document` (10), `numerical_date` (12), and `unanswerable` (7).
2. **`ragbench_benchmark_v2.json` (`v2.0.0`, 175 questions)**: Expanded evaluation suite with **157 answerable** and **18 unanswerable** questions across 7 categories, including hard-negative distractors (e.g., `ERR-409-SNAPSHOT` vs `ERR-409-DIM`, regional launch caps vs global limits, v2.x vs v3.0 deprecations):
   - `direct_factual`: 35
   - `semantic_paraphrase`: 30
   - `multi_document`: 28
   - `numerical_date`: 28
   - `partially_answerable`: 18
   - `ambiguous`: 18
   - `unanswerable`: 18

Every answerable evidence span `(filename, page_number, evidence)` in both `v1` and `v2` is verified programmatically against extracted corpus pages on every `pytest` run.

---

## Actual Observed Benchmark Results (`v2.0.0`, 175 Questions)

Measured on CPU (`torch 2.9.1+cpu`, 8 threads) using `sentence-transformers/all-MiniLM-L6-v2` and `cross-encoder/ms-marco-MiniLM-L-6-v2` (`top_k=5`, `candidate_k=20`, `rrf_k=60`, `batch_size=32`, uncached cold query pass after model warmup; retrieval-only without `GEMINI_API_KEY`):

### 1. Core Configurations & Adaptive Router

| Configuration | Chunks | Precision@5 | Recall@5 (95% CI) | MRR | NDCG@5 (95% CI) | P50 Total (ms) | P95 Total (ms) | P99 Total (ms) |
| --- | ---: | ---: | --- | ---: | --- | ---: | ---: | ---: |
| **A. Baseline (Dense)** | 63 | 0.2318 | 0.8514 `[0.799, 0.900]` | 0.7117 | 0.7249 `[0.671, 0.775]` | 36.65 | 170.80 | 194.69 |
| **B. Semantic Chunking** | 102 | 0.2127 | 0.8376 `[0.783, 0.892]` | 0.7228 | 0.7372 `[0.682, 0.794]` | **34.18** | 172.88 | 204.52 |
| **C. Hybrid RRF** | 63 | **0.2611** | **0.9278** `[0.887, 0.964]` | 0.7975 | 0.8090 `[0.765, 0.853]` | 36.89 | **163.08** | **179.50** |
| **D. Hybrid + Rerank** | 63 | 0.2535 | 0.9257 `[0.892, 0.962]` | **0.8714** | **0.8604** `[0.822, 0.903]` | 1717.12 | 2049.46 | 2401.12 |
| **E. Adaptive Router** | 63 | **0.2611** | 0.9225 `[0.885, 0.960]` | 0.8638 | 0.8514 `[0.811, 0.894]` | 1874.70 | 2613.38 | 2687.16 |

*(Note: Adaptive Router lowered mean total latency from `1708.63 ms` to `1527.47 ms` by routing 50/175 queries—39 `short_factual` + 11 `exact_identifier_lookup`—to fast Hybrid RRF without reranking, while improving `ambiguous` NDCG@5 from `0.6733` to `0.6925` and `multi_document` MRR from `0.9107` to `0.9286`. Its `P50` was higher because 80 `multi_hop_complex` queries used `candidate_k=25` + Multi-Query.)*

### 2. Per-Category Breakdown (`NDCG@5` / `MRR`)

| Category | A. Baseline | B. Semantic | C. Hybrid RRF | D. Hybrid + Rerank | E. Adaptive Router |
| --- | --- | --- | --- | --- | --- |
| `direct_factual` | 0.8033 / 0.7667 | 0.8521 / 0.8310 | 0.8684 / 0.8429 | **0.9198 / 0.9024** | 0.8752 / 0.8524 |
| `semantic_paraphrase` | 0.6545 / 0.6078 | 0.6766 / 0.6356 | 0.7424 / 0.6900 | **0.7737 / 0.7428** | **0.7737 / 0.7428** |
| `multi_document` | 0.7171 / 0.7780 | 0.6892 / 0.6994 | 0.8195 / 0.8304 | 0.8534 / 0.9107 | **0.8599 / 0.9286** |
| `numerical_date` | 0.7578 / 0.7560 | 0.8443 / 0.8512 | 0.8128 / 0.8155 | **0.9368 / 0.9821** | 0.9236 / 0.9643 |
| `partially_answerable` | 0.8363 / 0.7833 | 0.8201 / 0.7778 | 0.9034 / 0.8704 | **0.9684 / 0.9583** | **0.9684 / 0.9583** |
| `ambiguous` | 0.5398 / 0.5343 | 0.4404 / 0.4398 | 0.6881 / 0.7361 | 0.6733 / 0.7056 | **0.6925 / 0.7361** |

---

## Controlled Ablation Studies (`v2.0.0`, 175 Questions)

| Study Group | Variant | Chunks | Precision@5 | Recall@5 | MRR | NDCG@5 | Delta NDCG@5 | P50 Total (ms) | P95 Total (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `retrieval_method` | Dense Only (Baseline) | 63 | 0.2318 | 0.8514 | 0.7117 | 0.7249 | `0.0000` | 34.62 | 175.02 |
| `retrieval_method` | BM25 Lexical Only | 63 | 0.2561 | **0.9278** | **0.8572** | **0.8531** | `+0.1282` | 36.38 | 158.98 |
| `retrieval_method` | Hybrid RRF (50/50) | 63 | **0.2611** | **0.9278** | 0.7975 | 0.8090 | `+0.0841` | 36.52 | 151.93 |
| `chunking_strategy` | Fixed Recursive (512/64) | 63 | **0.2318** | **0.8514** | 0.7117 | 0.7249 | `0.0000` | 31.90 | 156.50 |
| `chunking_strategy` | Semantic Similarity (`0.75`) | 102 | 0.2127 | 0.8376 | **0.7228** | **0.7372** | `+0.0123` | 33.43 | 163.58 |
| `chunk_size_overlap` | Fixed 256 / Overlap 32 | 125 | 0.2217 | 0.8609 | 0.7517 | 0.7575 | `0.0000` | 39.66 | 166.91 |
| `chunk_size_overlap` | Fixed 512 / Overlap 64 | 63 | 0.2611 | 0.9278 | 0.7975 | 0.8090 | `+0.0515` | 38.02 | 166.35 |
| `chunk_size_overlap` | Fixed 1024 / Overlap 128 | 29 | **0.2675** | **0.9745** | **0.8824** | **0.8905** | `+0.1330` | 36.54 | 152.38 |
| `top_k_candidate_k` | Rerank `cand=10 -> top=5` | 63 | **0.2586** | **0.9310** | **0.8718** | **0.8635** | `0.0000` | **928.72** | **1200.69** |
| `top_k_candidate_k` | Rerank `cand=20 -> top=5` | 63 | 0.2535 | 0.9257 | 0.8714 | 0.8604 | `-0.0031` | 1724.13 | 2068.33 |
| `top_k_candidate_k` | Rerank `cand=30 -> top=5` | 63 | 0.2535 | 0.9257 | 0.8714 | 0.8604 | `-0.0031` | 2344.16 | 2696.09 |
| `rerank_performance` | Rerank `batch=8` (uncached) | 63 | 0.2535 | 0.9257 | 0.8714 | 0.8604 | `0.0000` | 1532.45 | 1885.57 |
| `rerank_performance` | Rerank `batch=32` (uncached) | 63 | 0.2535 | 0.9257 | 0.8714 | 0.8604 | `0.0000` | **1492.48** | **1680.30** |

### Advanced Retrieval Comparison (`v2.0.0`, 175 Questions)

| Mode | Precision@5 | Recall@5 | MRR | NDCG@5 | P50 Total (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hybrid RRF (Standard) | 0.2611 | 0.9278 | 0.7975 | 0.8090 | 11.40 |
| Hybrid + HyDE (offline template) | 0.2611 | 0.9310 | 0.7941 | 0.8084 | 22.36 |
| Hybrid + Multi-Query (offline split) | 0.2395 | 0.8747 | 0.7796 | 0.7686 | 29.55 |
| Hybrid + **Contextual Chunks** | **0.2713** | **0.9575** | **0.8256** | **0.8419** | 10.97 |
| Hybrid + Rerank (Standard) | 0.2535 | 0.9257 | 0.8714 | 0.8604 | 1717.12 |
| **Contextual Chunks + Hybrid Rerank** | **0.2764** | **0.9628** | **0.9214** | **0.9108** | 519.23 |

### Warm LRU Cache Impact (`v1.0.0`, 55 Questions, `hybrid_rerank`, Repeated Run)
- **Cold pass (Rep 1)**: `P50 = 371.30 ms`, `mean_rerank = 369.63 ms`, `rerank_cache_hit_rate = 0.000`
- **Warm pass (Rep 2)**: `P50 = 3.10 ms`, `mean_rerank = 0.09 ms`, `cumulative rerank_cache_hit_rate = 0.500` (100% cache hit on repeated queries)

---

## Limitations & Trade-Offs

1. **Chunk Size vs Context Precision**: In `chunk_size_overlap`, `1024/128` scored highest on retrieval (`0.9745` Recall@5) because 1024-char chunks span roughly half of each ~1.5–2 KB corpus document, increasing hit rate per chunk at the expense of larger, noisier context windows for generation.
2. **Candidate-K Saturation on Small Corpora**: On the 63-chunk corpus, `candidate_k=10` outperformed `candidate_k=20` and `30` (`0.8635` vs `0.8604` NDCG@5) while nearly halving CPU reranking latency (`928.72 ms` vs `1724.13 ms`). Similarly, `HyDE` and `Multi-Query` did not lift `hybrid_rerank` beyond `0.8604` because `candidate_k=20` already captured the relevant chunks before reranking; on larger corpora (10k+ chunks), first-stage recall expansion has greater headroom.
3. **Offline vs LLM-Backed Query Expansion**: Without `GEMINI_API_KEY`, `HyDE` and `Multi-Query` run deterministic offline templates/clause splitters. Offline rule-based Multi-Query hurt first-stage `hybrid` precision (`0.2611 -> 0.2395`) due to noisy sub-clause queries—demonstrating why LLM rewriting or Cross-Encoder filtering is needed when expanding queries.
4. **CPU Inference Bottleneck**: All local runs used 8-thread CPU inference (`cuda=False`); Cross-Encoder reranking dominates latency (`~930–1720 ms` vs `~35 ms` for Hybrid RRF), while `batch_size=32` cut `P99` rerank tail latency by `26.7%` (`2377 ms -> 1743 ms`) compared to `batch_size=8`.
5. **Generation / RAGAS Evaluation**: RAGAS metrics (`Faithfulness`, `Answer Relevancy`, `Context Precision`, `Context Recall`) require `GEMINI_API_KEY` and are reported as `N/A` in offline CI/benchmark runs.

---

## Setup & Usage

```powershell
cd C:\Users\kadam\.gemini\antigravity\scratch\ragbench
python -m pip install -r requirements.txt
python -m pip install -e ".[dev]" --no-build-isolation --no-deps

# Run full test suite (43 tests)
python -m pytest

# Launch Streamlit dashboard (Playground, Experiment Lab, Ablation Studies, Evaluation History)
python -m streamlit run src/ragbench/ui/app.py

# Run v2 benchmark via CLI
python -m ragbench.cli --dataset benchmarks/datasets/ragbench_benchmark_v2.json --strategies baseline semantic hybrid hybrid_rerank adaptive_router --gate-strategy hybrid_rerank --enforce-gates

# Run controlled ablation studies via CLI
python -m ragbench.cli --dataset benchmarks/datasets/ragbench_benchmark_v2.json --ablation
```
