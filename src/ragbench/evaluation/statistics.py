"""Statistical evaluation utilities: bootstrap confidence intervals, percentiles, and repeated runs."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Sequence

import numpy as np


@dataclass(frozen=True)
class ConfidenceInterval:
    """Summary statistic with bootstrap confidence interval bounds."""

    mean: float
    std: float
    ci_lower: float
    ci_upper: float
    confidence: float
    n: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible dict."""
        return asdict(self)


@dataclass(frozen=True)
class LatencyPercentiles:
    """Latency distribution summary in milliseconds."""

    mean_ms: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    min_ms: float
    max_ms: float
    n: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible dict."""
        return asdict(self)


def bootstrap_confidence_interval(
    values: Sequence[float],
    confidence: float = 0.95,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> ConfidenceInterval:
    """Compute a deterministic non-parametric percentile bootstrap confidence interval."""
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be strictly between 0 and 1.")
    if n_bootstrap <= 0:
        raise ValueError("n_bootstrap must be positive.")
    if not values:
        return ConfidenceInterval(
            mean=0.0,
            std=0.0,
            ci_lower=0.0,
            ci_upper=0.0,
            confidence=confidence,
            n=0,
        )

    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    mean_val = float(np.mean(arr))
    std_val = float(np.std(arr, ddof=1)) if n > 1 else 0.0

    if n == 1 or np.all(arr == arr[0]):
        return ConfidenceInterval(
            mean=mean_val,
            std=std_val,
            ci_lower=mean_val,
            ci_upper=mean_val,
            confidence=confidence,
            n=n,
        )

    rng = np.random.default_rng(seed)
    indices = rng.integers(0, n, size=(n_bootstrap, n))
    boot_means = np.mean(arr[indices], axis=1)

    alpha = 1.0 - confidence
    lower = float(np.percentile(boot_means, 100.0 * (alpha / 2.0)))
    upper = float(np.percentile(boot_means, 100.0 * (1.0 - alpha / 2.0)))

    return ConfidenceInterval(
        mean=mean_val,
        std=std_val,
        ci_lower=lower,
        ci_upper=upper,
        confidence=confidence,
        n=n,
    )


def compute_latency_percentiles(latencies_ms: Sequence[float]) -> LatencyPercentiles:
    """Compute mean, p50, p95, p99, min, and max latency in milliseconds."""
    if not latencies_ms:
        return LatencyPercentiles(
            mean_ms=0.0,
            p50_ms=0.0,
            p95_ms=0.0,
            p99_ms=0.0,
            min_ms=0.0,
            max_ms=0.0,
            n=0,
        )
    arr = np.asarray(latencies_ms, dtype=np.float64)
    return LatencyPercentiles(
        mean_ms=float(np.mean(arr)),
        p50_ms=float(np.percentile(arr, 50)),
        p95_ms=float(np.percentile(arr, 95)),
        p99_ms=float(np.percentile(arr, 99)),
        min_ms=float(np.min(arr)),
        max_ms=float(np.max(arr)),
        n=len(arr),
    )


def compute_metric_confidence_intervals(
    per_query_metrics: Sequence[dict[str, float]],
    confidence: float = 0.95,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict[str, dict[str, Any]]:
    """Compute bootstrap confidence intervals for every metric across evaluated queries."""
    valid = [m for m in per_query_metrics if m]
    if not valid:
        return {}

    keys = list(valid[0].keys())
    intervals: dict[str, dict[str, Any]] = {}
    for key in keys:
        vals = [float(item[key]) for item in valid if key in item]
        ci = bootstrap_confidence_interval(
            vals, confidence=confidence, n_bootstrap=n_bootstrap, seed=seed
        )
        intervals[key] = ci.to_dict()
    return intervals


def summarize_repeated_runs(
    run_metric_dicts: Sequence[dict[str, float]],
    confidence: float = 0.95,
) -> dict[str, dict[str, float]]:
    """Summarize repeated experimental runs (mean, std, and normal-approx CI across runs)."""
    valid = [d for d in run_metric_dicts if d]
    if not valid:
        return {}

    # Normal z-critical for common confidence levels (90%, 95%, 99%), fallback 1.96
    z_map = {0.90: 1.6449, 0.95: 1.96, 0.99: 2.5758}
    z = z_map.get(round(confidence, 2), 1.96)

    keys = sorted({k for d in valid for k in d})
    summary: dict[str, dict[str, float]] = {}
    for key in keys:
        vals = [float(d[key]) for d in valid if key in d]
        if not vals:
            continue
        arr = np.asarray(vals, dtype=np.float64)
        n = len(arr)
        mean_val = float(np.mean(arr))
        std_val = float(np.std(arr, ddof=1)) if n > 1 else 0.0
        sem = std_val / math.sqrt(n) if n > 1 else 0.0
        summary[key] = {
            "mean": mean_val,
            "std": std_val,
            "sem": sem,
            "ci_lower": mean_val - z * sem,
            "ci_upper": mean_val + z * sem,
            "min": float(np.min(arr)),
            "max": float(np.max(arr)),
            "n_runs": float(n),
        }
    return summary
