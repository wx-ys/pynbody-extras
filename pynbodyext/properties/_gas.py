"""Shared units and shell definitions for particle gas measurements."""

from typing import Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.calculate import BinAxis, CalcRuntime
from pynbodyext.calculate.bins._measurements._gas_maps import (
    gas_volume as gas_volume,
    temperature_cuts as temperature_cuts,
)
from pynbodyext.calculate.bins._measurements._radial import gas_scalar as gas_scalar
from pynbodyext.calculate.params import RuntimeValueResolver, resolve_value_for
from pynbodyext.calculate.params.fields import record_init_value
from pynbodyext.util.arrays import increasing_edges as _boundaries


def freeze_axis(calculator: Any, name: str) -> None:
    """Keep numeric axis values replayable even for long NumPy arrays.

    Large arrays normally contribute only a digest to the recipe. Preserve
    each boundary and its units so cosmological factors still resolve in
    the context of the input snapshot.
    """
    values = getattr(calculator, name)
    if not isinstance(values, np.ndarray) or values.ndim != 1 or values.dtype.kind not in "iuf":
        return
    edges = tuple(map(float, values))
    if isinstance(values, SimArray) and units.has_unit(values):
        edges = tuple(SimArray(x, values.units) for x in edges)
    setattr(calculator, name, edges)
    record_init_value(calculator, name, edges)


def resolve_shell_params(
    runtime: CalcRuntime, values: dict[str, Any], spatial_key: str = "radial_edges"
) -> dict[str, Any]:
    """Resolve mixed sequences of literal, unit-bearing and calculated boundaries."""
    for name, target in ((spatial_key, runtime.sim["pos"].units), ("temperature_cuts", "K")):
        if isinstance(values.get(name), (list, tuple)):
            resolver = RuntimeValueResolver(runtime.ctx, runtime.input, ("init", name))
            values[name] = [resolve_value_for(resolver, edge, target_units=target) for edge in values[name]]
    return values


def shell_axis(params: Any, spatial_key: str = "radial_edges") -> tuple[BinAxis, np.ndarray, np.ndarray]:
    edges = _boundaries(getattr(params, spatial_key), spatial_key)
    if edges.size < 2 or edges[0] < 0:
        raise ValueError(f"{spatial_key} must contain at least two nonnegative radii.")
    cuts = temperature_cuts(params.temperature_cuts)
    axis = BinAxis("r", "r", edges[:-1], edges[1:], include_rightmost=False)
    return axis, edges, cuts
