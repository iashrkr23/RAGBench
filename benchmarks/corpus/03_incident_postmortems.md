# Meridian Cloud Incident Postmortem Registry (2025)

## Incident INC-2025-014: EU-Central Query Latency Spike
- **Date:** January 18, 2025
- **Duration:** 27 minutes (14:12 UTC to 14:39 UTC)
- **Severity:** SEV-2
- **Affected Regions:** `eu-central-1` (Frankfurt)
- **Root Cause:** An automated index compaction job saturated NVMe I/O bandwidth on 3 storage nodes simultaneously after a configuration flag (`compaction_concurrency=8`) was pushed without canary rollout. Dense queries returned `ERR-503-SHARD` on 4.8% of requests while P99 latency rose from 42 ms to 890 ms.
- **Resolution & Remediation:** Engineers throttled `compaction_concurrency` back to `2` at 14:33 UTC and added an admission-control guard preventing more than one shard compaction per rack.

## Incident INC-2025-029: Ingestion Rejection During Schema Rollout
- **Date:** April 9, 2025
- **Duration:** 14 minutes (09:05 UTC to 09:19 UTC)
- **Severity:** SEV-3
- **Affected Regions:** `us-east-1` (Virginia)
- **Root Cause:** A customer pipeline upgraded its embedding worker from `all-MiniLM-L6-v2` (384d) to `bge-large-en-v1.5` (1024d) while writing to an existing 384-dimensional collection. HeliosDB properly rejected mismatched batches with `ERR-409-DIM`, halting overnight document ingestion.
- **Resolution & Remediation:** Customer created a shadow 1024-dimensional collection using dual-write migration (`heliosctl migrate --target-dim 1024`) and switched read aliases at 09:19 UTC.

## Incident INC-2025-041: Burst Rate Limiter False Positives
- **Date:** August 22, 2025
- **Duration:** 19 minutes (18:40 UTC to 18:59 UTC)
- **Severity:** SEV-2
- **Affected Regions:** `us-west-2` (Oregon), `ap-southeast-1` (Singapore)
- **Root Cause:** A sliding-window Redis counter clock drift of 18 seconds caused Enterprise burst traffic below 40,000 QPM to be prematurely throttled with `ERR-429-BURST`.
- **Resolution & Remediation:** Rate-limiter gateways were switched to monotonic local token buckets synchronized every 5 seconds, eliminating clock-skew rejections.
