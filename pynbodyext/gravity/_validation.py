"""Validate scalar settings before allocating fields or entering native loops."""

from typing import Any

import numpy as np


def integer(value: Any, name: str, low: int, high: int = 2**31 - 1) -> int:
    """Validate an integer before conversion to a native size or thread count."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or not low <= value <= high:
        raise ValueError(f"{name} must be an integer in [{low}, {high}].")
    return int(value)


def scalar(value: Any, name: str, *, positive: bool = False) -> float:
    """Return a finite numerical setting in source units."""
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, float, np.floating, np.integer))
        or not np.isfinite(value)
        or value < 0
        or (positive and value == 0)
    ):
        raise ValueError(f"{name} must be finite and {'positive' if positive else 'nonnegative'}.")
    return float(value)
