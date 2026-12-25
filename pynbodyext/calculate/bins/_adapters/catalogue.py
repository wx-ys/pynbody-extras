"""Assign catalogue columns to bin axes and retain stable row indices."""

from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import ArrayLike

from pynbodyext.kernels.catalogue import _bounds

if TYPE_CHECKING:
    from pynbodyext.calculate.bins.axes import BinAxis


def _axis(edges: ArrayLike, unit: Any = "1") -> tuple[np.ndarray, "BinAxis"]:
    from pynbodyext.calculate.bins.axes import BinAxis

    bounds = _bounds(edges, unit)
    return bounds, BinAxis("sample", "sample", bounds[:-1], bounds[1:], include_rightmost=True)


def _group_rows(index: np.ndarray, size: int) -> tuple[np.ndarray, list[np.ndarray]]:
    """Return counts and original rows per bin, skipping BinAxis's -1 sentinel."""
    from pynbodyext.calculate.bins._membership import stable_rows

    counts, ordered = stable_rows(index, index >= 0, size)
    return counts, np.split(ordered, counts.cumsum()[:-1])
