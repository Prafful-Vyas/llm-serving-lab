"""Percentiles, summaries and bootstrap confidence intervals used by every report."""

import math
import random
import statistics


def pct(values, p: float) -> float:
    """Linear-interpolated percentile, p in [0, 1]; NaN for no data."""
    s = sorted(v for v in values if v is not None)
    if not s:
        return float("nan")
    k = (len(s) - 1) * p
    lo, hi = math.floor(k), min(math.floor(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def median_spread(values) -> dict:
    """Median and min-max over repeats (the lab reports repeats this way)."""
    v = [x for x in values if x is not None and not math.isnan(x)]
    if not v:
        return {"median": float("nan"), "min": float("nan"), "max": float("nan"), "n": 0}
    return {"median": statistics.median(v), "min": min(v), "max": max(v), "n": len(v)}


def bootstrap_ci(successes: list[bool], iters: int = 2000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float, float]:
    """Accuracy with a percentile bootstrap CI: (mean, low, high)."""
    if not successes:
        return float("nan"), float("nan"), float("nan")
    rng = random.Random(seed)
    n = len(successes)
    means = sorted(sum(successes[rng.randrange(n)] for _ in range(n)) / n for _ in range(iters))
    return sum(successes) / n, means[int(iters * alpha / 2)], means[int(iters * (1 - alpha / 2)) - 1]


def paired_bootstrap_diff(a: list[bool], b: list[bool], iters: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Difference in accuracy (a - b) on the same items, with a 95% CI."""
    assert len(a) == len(b) and a
    rng = random.Random(seed)
    n = len(a)
    diffs = []
    for _ in range(iters):
        idx = [rng.randrange(n) for _ in range(n)]
        diffs.append(sum(a[i] - b[i] for i in idx) / n)
    diffs.sort()
    return (sum(a) - sum(b)) / n, diffs[int(iters * 0.025)], diffs[int(iters * 0.975) - 1]
