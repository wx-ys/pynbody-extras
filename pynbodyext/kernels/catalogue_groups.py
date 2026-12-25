"""Assign catalogue columns to bin axes and retain stable row indices."""

from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from pynbodyext.kernels.catalogue import _bounds
from pynbodyext.kernels.intervals import SampleAxis, stable_rows


def _axis(edges: ArrayLike, unit: Any = "1") -> tuple[np.ndarray, SampleAxis]:
    bounds = _bounds(edges, unit)
    return bounds, SampleAxis(bounds)


def _group_rows(index: np.ndarray, size: int) -> tuple[np.ndarray, list[np.ndarray]]:
    """Return counts and original rows per bin, skipping BinAxis's -1 sentinel."""
    counts, ordered = stable_rows(index, index >= 0, size)
    return counts, np.split(ordered, counts.cumsum()[:-1])
