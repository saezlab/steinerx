"""Shared internal validation helpers for SteinerX Python adapters."""

from __future__ import annotations

import math
import numbers
from typing import Any


def coerce_nonneg_finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    fval = float(value)
    if not math.isfinite(fval) or fval < 0.0:
        raise ValueError(f"{name} must be finite and nonnegative, got {fval}")
    return fval
