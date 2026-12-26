"""Validate stellar bins and the particle frame of an upstream bin plan."""

from typing import Any

from pynbodyext.calculate.bins.axes import BinAxis
from pynbodyext.calculate.nodes.base import CalculatorBase
from pynbodyext.util.arrays import increasing_edges


def stellar_axis(name: str, values: Any) -> BinAxis:
    """Use nonnegative stellar time or radius intervals including the final edge."""
    edges = increasing_edges(values, name)
    if len(edges) < 2 or edges[0] < 0:
        raise ValueError(f"{name} requires at least two nonnegative edges.")
    return BinAxis(name, name, edges[:-1], edges[1:], include_rightmost=True)


def _same_frame(bins: Any, measurement: str = "the measurement", argument: str = "bins") -> None:
    if isinstance(bins, CalculatorBase) and bins.scope.transforms:
        raise ValueError(f"Apply transforms to {measurement} or its Pipeline instead of {argument}.")
