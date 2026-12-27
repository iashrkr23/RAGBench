# HeliosDB Observability, Compaction Tuning, and Telemetry Reference

## 1. Compaction Concurrency and I/O Guardrails

Background HNSW segment compaction merges tombstone-deleted vectors and rebalances graph edges. Setting `compaction_concurrency` too high can saturate NVMe bandwidth and starve query threads:

- **Default Safe Setting:** `compaction_concurrency = 2` (caps background merge workers at 2 per storage node).
- **Maximum Recommended Setting:** `compaction_concurrency = 4` on dedicated IOPS-provisioned NVMe instances (`i4i.4xlarge` or larger). Values above 4 are blocked by the admission-control guard introduced after Incident INC-2025-014.
- **Rack Isolation Rule:** No more than 1 shard compaction may execute simultaneously per physical availability rack.

## 2. Prometheus & OpenTelemetry Metrics

HeliosDB exposes `/metrics` in Prometheus format on port `9108` and emits OpenTelemetry (OTel) gRPC traces on port `4317`:

- `helios_query_duration_ms` (histogram): Tracks `p50`, `p95`, and `p99` end-to-end query latency. Warning alert fires when `p99 > 120 ms` for 5 consecutive minutes; critical page fires when `p99 > 350 ms`.
- `helios_rerank_queue_depth` (gauge): Number of candidate batches awaiting Cross-Encoder scoring. Alert threshold is `> 64` queued batches.
- `helios_wal_lag_seconds` (gauge): Replication lag between primary shard and standby replicas. Critical alert threshold is `> 10 seconds` (distinct from the 5-second synchronization interval used by rate-limiter token buckets).

## 3. Log Retention and Audit Exports

Operational query logs are retained in hot storage for 30 days on Growth Tier and 90 days on Enterprise Tier. Immutable security audit logs (`Auditor` RBAC role) are retained for 365 days by default (distinct from the 7-day soft-delete collection quarantine).
