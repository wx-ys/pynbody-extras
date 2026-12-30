"""Validate scalar settings before allocating fields or entering native loops."""

import os
from typing import Any

import numpy as np


def integer(value: Any, name: str, low: int, high: int = 2**31 - 1) -> int:
    """Validate an integer before conversion to a native size or thread count."""
    if (
        isinstance(value, (bool, np.bool_, np.timedelta64))
        or not isinstance(value, (int, np.integer))
        or not low <= value <= high
    ):
        raise ValueError(f"{name} must be an integer in [{low}, {high}].")
    return int(value)


def scalar(value: Any, name: str, *, positive: bool = False) -> float:
    """Return a finite numerical setting in source units."""
    if (
        isinstance(value, (bool, np.bool_, np.timedelta64))
        or not isinstance(value, (int, float, np.floating, np.integer))
        or not np.isfinite(value)
        or value < 0
        or (positive and value == 0)
    ):
        raise ValueError(f"{name} must be finite and {'positive' if positive else 'nonnegative'}.")
    return float(value)


def real_array(values: Any, name: str) -> np.ndarray:
    """Check the original column before copying, promoting or stripping masks."""
    if isinstance(values, (list, tuple)):
        from pynbodyext.util.arrays import array_unit_source

        array_unit_source(values)
    result = np.asarray(values)
    if result.dtype.kind not in "iuf" or np.ma.is_masked(values):
        raise ValueError(f"{name} must contain unmasked real numbers.")
    return result


def worker_limit(value: Any, name: str, minimum: int) -> int:
    """Treat an explicit worker count as a ceiling. Zero inherits the native setting."""
    return min(integer(value, name, minimum), os.cpu_count() or 1)
