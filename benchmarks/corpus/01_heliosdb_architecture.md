# HeliosDB Vector Engine Architecture (v3.4)

## 1. Storage and Indexing Subsystem

HeliosDB is a distributed hybrid search and vector database designed for low-latency retrieval-augmented generation workloads. Every collection in HeliosDB is partitioned into horizontal shards using consistent hashing on the document identifier (`doc_id`). By default, a collection starts with 4 primary shards and a replication factor of 2 across availability zones.

For dense vector indexing, HeliosDB implements Hierarchical Navigable Small World (HNSW) graphs backed by memory-mapped write-ahead logs (WAL). The default HNSW construction parameters are `ef_construction = 200` and `M = 16`, with query-time `ef_search = 128`. Collections exceeding 10 million vectors automatically enable Product Quantization (PQ8) compression, reducing RAM footprint by 74% with a typical recall@10 drop below 1.2%.

## 2. Hybrid Scoring and Fusion

In addition to dense cosine and dot-product similarity, HeliosDB maintains an inverted BM25F index per shard with fields weighted as `title: 2.5`, `section_heading: 1.8`, and `body: 1.0`. When hybrid mode is enabled, HeliosDB executes dense HNSW search and BM25F lexical search concurrently and combines candidate rankings via Reciprocal Rank Fusion (RRF) with default smoothing constant `k = 60`.

## 3. Metadata Filtering and Pre-Filtering Strategy

Queries may include boolean metadata filters on `tenant_id`, `document_type`, and `created_year`. When filter selectivity exceeds 15% of the shard cardinality, HeliosDB applies HNSW graph pre-filtering using roaring bitmaps. When selectivity falls below 15%, the planner switches to exact brute-force SIMD scan over the filtered subset to prevent graph disconnection and recall degradation.

## 4. Embedding Model Compatibility

HeliosDB supports vector dimensions from 128 up to 4096. Mixing vectors of differing dimensions within the same collection triggers error `ERR-409-DIM` at ingestion time. The recommended lightweight production embedding model is `all-MiniLM-L6-v2` (384 dimensions), while high-accuracy enterprise deployments typically select `bge-large-en-v1.5` (1024 dimensions).
