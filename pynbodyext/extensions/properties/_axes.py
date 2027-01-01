"""Build physical intervals and reduce their particle memberships."""

from math import fsum
from typing import Any

import numpy as np

from pynbodyext.calculate.bins.axes import BinAxis
from pynbodyext.calculate.nodes.base import CalculatorBase
from pynbodyext.util.arrays import increasing_edges


def group_totals(group: np.ndarray, values: np.ndarray, size: int) -> np.ndarray:
    """Sum each occupied group before rounding or converting its net amount."""
    order = np.argsort(group, kind="stable")
    offsets = np.searchsorted(group[order], np.arange(size + 1))
    result = np.zeros(size)
    ordered = values[order]
    counts = np.diff(offsets)
    single = np.flatnonzero(counts == 1)
    result[single] = ordered[offsets[single]]
    for key in np.flatnonzero(counts > 1):
        result[key] = fsum(ordered[offsets[key] : offsets[key + 1]])
    return result


def stellar_axis(name: str, values: Any) -> BinAxis:
    """Use nonnegative stellar time or radius intervals including the final edge."""
    edges = increasing_edges(values, name)
    if len(edges) < 2 or edges[0] < 0:
        raise ValueError(f"{name} requires at least two nonnegative edges.")
    return BinAxis(name, name, edges[:-1], edges[1:], include_rightmost=True)


def _same_frame(bins: Any, measurement: str = "the measurement", argument: str = "bins") -> None:
    if isinstance(bins, CalculatorBase) and bins.scope.transforms:
        raise ValueError(f"Apply transforms to {measurement} or its Pipeline instead of {argument}.")
