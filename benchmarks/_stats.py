"""Shared percentile estimators for SteinerX benchmark scripts."""

from __future__ import annotations

import math
from collections.abc import Sequence

P95_METHOD = "nearest_rank"
QUARTILE_METHOD = "linear_interpolation"


def nearest_rank_percentile(values: Sequence[float], pct: float) -> float:
    """Nearest-rank percentile matching Rust/C++ benchmark drivers.

    For ``n`` sorted samples and percentile ``pct`` in ``(0, 100]``, returns
    ``ordered[ceil((pct / 100) * n) - 1]``.
    """
    ordered = sorted(values)
    if not ordered:
        raise ValueError("nearest_rank_percentile requires at least one value")
    idx = max(0, min(len(ordered) - 1, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return float(ordered[idx])


def interpolated_percentile(values: Sequence[float], pct: float) -> float:
    """Linear-interpolation (Type 7 / NumPy default) percentile for summary IQRs."""
    ordered = sorted(values)
    if not ordered:
        raise ValueError("interpolated_percentile requires at least one value")
    if len(ordered) == 1:
        return float(ordered[0])
    pos = (pct / 100.0) * (len(ordered) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(ordered[lo])
    frac = pos - lo
    return float(ordered[lo] * (1.0 - frac) + ordered[hi] * frac)
