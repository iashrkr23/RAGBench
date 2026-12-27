# Meridian Cloud Backup, Snapshots, and Disaster Recovery Guide

## 1. Automated Snapshot Cadence and Retention

HeliosDB clusters on paid tiers perform incremental S3-backed snapshots without blocking write traffic. Snapshot schedules differ by tier:

- **Developer Tier:** Manual exports only; automated snapshots are not available.
- **Growth Tier:** Automated snapshots every 6 hours, retained for 14 days, Recovery Point Objective (RPO) of 6 hours, and Recovery Time Objective (RTO) of 45 minutes.
- **Enterprise Dedicated Tier:** Continuous WAL shipping plus hourly snapshots, retained for 90 days, RPO of 5 minutes, and RTO of 15 minutes.
- **Platinum DR Add-On:** Cross-region synchronous WAL mirroring between paired regions (`us-east-1` <-> `us-west-2`, or `eu-central-1` <-> `eu-west-1` Dublin), achieving RPO under 30 seconds and RTO of 4 minutes.

## 2. Snapshot Error Codes and Hard-Negative Diagnostics

Snapshot exports use optimistic manifest locking. Note the distinction between ingestion and snapshot errors:

- **`ERR-409-SNAPSHOT`:** Concurrent snapshot export conflict when two manual backup jobs target the same shard within a 30-second window. Unlike `ERR-409-DIM` (vector dimension mismatch during ingestion), `ERR-409-SNAPSHOT` resolves automatically once the active export finishes and requires no schema migration.
- **`ERR-504-RESTORE`:** Snapshot restore timed out waiting for cold object storage hydration (> 1,800 seconds). Retry with `heliosctl restore --parallel-streams 8`.

## 3. 2025 Disaster Recovery Drills

Meridian SRE conducts quarterly failover drills. In the **May 28, 2025** drill in `us-east-1`, an Enterprise Dedicated cluster failed over 4.2 TB of WAL and HNSW segments to `us-west-2` in **11 minutes 40 seconds**, beating the 15-minute RTO target. During the **October 3, 2025** EU drill, `eu-central-1` failed over solely to `eu-west-1` (Dublin) to uphold EEA data residency guarantees.
