"""Shared units and shell definitions for particle gas measurements."""

from typing import Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap

from pynbodyext.calculate import BinAxis, CalcRuntime
from pynbodyext.calculate.params import RuntimeValueResolver, resolve_value_for
from pynbodyext.calculate.params.fields import record_init_value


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


def gas_scalar(
    sim: SimSnap,
    field: str | SimArray,
    target: Any,
    *,
    positive: bool = False,
    signed: bool = False,
    role: str | None = None,
) -> np.ndarray:
    """Read a supplied scalar name or an explicitly resolved, aligned gas field."""
    name = role or (field if isinstance(field, str) else "Gas input")
    with sim.lazy_derive_off:
        array = sim[field] if isinstance(field, str) else field
    if array.shape != (len(sim),) or np.asarray(array).dtype.kind not in "iuf":
        raise ValueError(f"{name} must contain one real value per particle.")
    values = np.asarray(array, dtype=float)
    if not (target == "1" and not units.has_unit(array)):
        values = values * array.units.ratio(target, **sim.conversion_context())
    if not np.isfinite(values).all():
        raise ValueError(f"{name} values must be finite.")
    if positive and np.any(values <= 0):
        raise ValueError(f"{name} values must be positive.")
    if not signed and np.any(values < 0):
        raise ValueError(f"{name} values must be nonnegative.")
    return values


def gas_volume(sim: SimSnap) -> np.ndarray:
    """Physical volumes m/rho in cm³, retaining the active particle order."""
    if len(sim.gas) != len(sim):
        raise ValueError("Select gas particles before measuring gas volumes.")
    mass = gas_scalar(sim, "mass", "g")
    density = gas_scalar(sim, "rho", "g cm^-3", positive=True)
    return mass / density


def _boundaries(values: Any, name: str) -> np.ndarray:
    edges = np.atleast_1d(np.asarray(values, dtype=float))
    if edges.ndim != 1 or not np.isfinite(edges).all() or np.any(np.diff(edges) <= 0):
        raise ValueError(f"{name} must be a finite, strictly increasing one-dimensional sequence.")
    return edges


def resolve_shell_params(
    runtime: CalcRuntime, values: dict[str, Any], spatial_key: str = "radial_edges"
) -> dict[str, Any]:
    """Resolve mixed sequences of literal, unit-bearing and calculated boundaries."""
    for name, target in ((spatial_key, runtime.sim["pos"].units), ("temperature_cuts", "K")):
        if isinstance(values.get(name), (list, tuple)):
            resolver = RuntimeValueResolver(runtime.ctx, runtime.input, ("init", name))
            values[name] = [resolve_value_for(resolver, edge, target_units=target) for edge in values[name]]
    return values


def temperature_cuts(values: Any) -> np.ndarray:
    cuts = _boundaries(values, "temperature_cuts")
    if cuts.size and cuts[0] <= 0:
        raise ValueError("temperature_cuts must be positive.")
    return cuts


def shell_axis(params: Any, spatial_key: str = "radial_edges") -> tuple[BinAxis, np.ndarray, np.ndarray]:
    edges = _boundaries(getattr(params, spatial_key), spatial_key)
    if edges.size < 2 or edges[0] < 0:
        raise ValueError(f"{spatial_key} must contain at least two nonnegative radii.")
    cuts = temperature_cuts(params.temperature_cuts)
    axis = BinAxis("r", "r", edges[:-1], edges[1:], include_rightmost=False)
    return axis, edges, cuts
