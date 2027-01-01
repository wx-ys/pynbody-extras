"""Shared units and shell definitions for particle gas measurements."""

from typing import Any

import numpy as np

from pynbodyext.calculate.bins.axes import BinAxis
from pynbodyext.calculate.nodes.sequences import resolve_sequence
from pynbodyext.calculate.runtime.runtime import CalcRuntime
from pynbodyext.kernels.gas import temperature_cuts
from pynbodyext.util.arrays import increasing_edges as _boundaries


def resolve_shell_params(
    runtime: CalcRuntime, values: dict[str, Any], spatial_key: str | tuple[str, ...] = "radial_edges"
) -> dict[str, Any]:
    """Resolve mixed sequences of literal, unit-bearing and calculated boundaries."""
    keys = (spatial_key,) if isinstance(spatial_key, str) else spatial_key
    for name in keys:
        if name in values:
            radial = name in ("radial_edges", "rmin", "rmax")
            resolve_sequence(runtime, values, name, runtime.sim["pos"].units, deferred="native" if radial else None)
    if "temperature_cuts" in values:
        resolve_sequence(runtime, values, "temperature_cuts", "K", deferred="native")
    return values


def shell_axis(params: Any, spatial_key: str = "radial_edges") -> tuple[BinAxis, np.ndarray, np.ndarray]:
    edges = _boundaries(getattr(params, spatial_key), spatial_key)
    if edges.size < 2 or edges[0] < 0:
        raise ValueError(f"{spatial_key} must contain at least two nonnegative radii.")
    cuts = temperature_cuts(getattr(params, "temperature_cuts", ()))
    axis = BinAxis("r", "r", edges[:-1], edges[1:], include_rightmost=False)
    return axis, edges, cuts
