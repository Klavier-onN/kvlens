from __future__ import annotations

import math
from typing import Dict, List


def percentile(sorted_values: List[float], q: float) -> float:
    """Nearest-rank percentile, matching the KVLens web engine."""
    if not sorted_values:
        return 0.0
    rank = max(1, math.ceil(q * len(sorted_values)))
    return sorted_values[min(len(sorted_values) - 1, rank - 1)]


def summarize(values: List[float]) -> Dict[str, float]:
    if not values:
        return {k: 0.0 for k in ("mean", "p50", "p90", "p95", "p99", "min", "max")}
    ordered = sorted(values)
    n = len(ordered)
    return {
        "mean": round(sum(ordered) / n, 2),
        "p50": round(percentile(ordered, 0.50), 2),
        "p90": round(percentile(ordered, 0.90), 2),
        "p95": round(percentile(ordered, 0.95), 2),
        "p99": round(percentile(ordered, 0.99), 2),
        "min": round(ordered[0], 2),
        "max": round(ordered[-1], 2),
    }
