"""Axis conventions for stellar measurements and historical sequence imports."""

from typing import Any

from pynbodyext.calculate import BinAxis
from pynbodyext.calculate.nodes._sequences import _resolve_sequence as _resolve_sequence, freeze_axis as freeze_axis
from pynbodyext.util.arrays import increasing_edges


def stellar_axis(name: str, values: Any) -> BinAxis:
    """Use nonnegative stellar time or radius intervals including the final edge."""
    edges = increasing_edges(values, name)
    if len(edges) < 2 or edges[0] < 0:
        raise ValueError(f"{name} requires at least two nonnegative edges.")
    return BinAxis(name, name, edges[:-1], edges[1:], include_rightmost=True)
