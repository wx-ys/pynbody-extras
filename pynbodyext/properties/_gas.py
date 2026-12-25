"""Shared units and shell definitions for particle gas measurements."""

from typing import Any

import numpy as np

from pynbodyext.calculate import BinAxis, CalcRuntime
from pynbodyext.calculate.bins._measurements._gas_maps import (
    temperature_cuts as temperature_cuts,
)
from pynbodyext.calculate.nodes._sequences import _resolve_sequence
from pynbodyext.util._particle_fields import gas_scalar as gas_scalar, gas_volume as gas_volume
from pynbodyext.util.arrays import increasing_edges as _boundaries


def resolve_shell_params(
    runtime: CalcRuntime, values: dict[str, Any], spatial_key: str = "radial_edges"
) -> dict[str, Any]:
    """Resolve mixed sequences of literal, unit-bearing and calculated boundaries."""
    for name, target in ((spatial_key, runtime.sim["pos"].units), ("temperature_cuts", "K")):
        if name in values:
            _resolve_sequence(runtime, values, name, target)
    return values


def shell_axis(params: Any, spatial_key: str = "radial_edges") -> tuple[BinAxis, np.ndarray, np.ndarray]:
    edges = _boundaries(getattr(params, spatial_key), spatial_key)
    if edges.size < 2 or edges[0] < 0:
        raise ValueError(f"{spatial_key} must contain at least two nonnegative radii.")
    cuts = temperature_cuts(params.temperature_cuts)
    axis = BinAxis("r", "r", edges[:-1], edges[1:], include_rightmost=False)
    return axis, edges, cuts
