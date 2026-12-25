"""Shared scalar, unit and weight checks for particle measurements."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from pynbody import units

from pynbodyext.util.arrays import _box_length, physical_unit

if TYPE_CHECKING:
    from pynbody.array import SimArray
    from pynbody.snapshot import SimSnap


def check_field_names(*names: str) -> None:
    """Validate particle column names without selecting a particle population."""
    if any(not isinstance(name, str) or not name.strip() for name in names):
        raise ValueError("Field names must be nonempty strings.")


def _real_scalar(value: Any) -> bool:
    return np.isscalar(value) and np.asarray(value).dtype.kind in "iuf"


def _readonly_column(array: np.ndarray, scale: float, *, borrow_single: bool = False) -> np.ndarray:
    """Borrow singles only for readers that promote before arithmetic."""
    if scale != 1:
        values = np.multiply(array, scale, dtype=float)
    elif borrow_single and array.dtype == np.float32 and array.flags.aligned:
        values = array.view()
    else:
        values = np.asarray(array, dtype=float).view()
    values.flags.writeable = False
    return values


def _physical(sim: SimSnap, field: str, unit: str, *, readonly: bool = False) -> np.ndarray:
    """Convert in double precision while the cosmological context is available."""
    array = sim[field]
    scale = array.units.ratio(unit, **sim.conversion_context())
    values = _readonly_column(np.asarray(array), scale) if readonly else np.asarray(array, dtype=float) * scale
    if not np.isfinite(values).all():
        raise ValueError(f"Particle field {field!r} must be finite.")
    return values


def gas_scalar(
    sim: SimSnap,
    field: str | SimArray,
    target: Any,
    *,
    positive: bool = False,
    signed: bool = False,
    role: str | None = None,
    readonly: bool = False,
    borrow_single: bool = False,
) -> np.ndarray:
    """Read a supplied scalar name or an explicitly resolved, aligned gas field."""
    name = role or (field if isinstance(field, str) else "Gas input")
    with sim.lazy_derive_off:
        array = sim[field] if isinstance(field, str) else field
    raw = np.asarray(array)
    if raw.shape != (len(sim),) or raw.dtype.kind not in "iuf":
        raise ValueError(f"{name} must contain one real value per particle.")
    unitless = target == "1" and not units.has_unit(array)
    scale = 1.0 if unitless else array.units.ratio(target, **sim.conversion_context())
    if readonly:
        values = _readonly_column(raw, scale, borrow_single=borrow_single)
    else:
        values = np.asarray(raw, dtype=float)
        if not unitless:
            values = values * scale
    if not np.isfinite(values).all():
        raise ValueError(f"{name} values must be finite.")
    if positive and np.any(values <= 0):
        raise ValueError(f"{name} values must be positive.")
    if not signed and np.any(values < 0):
        raise ValueError(f"{name} values must be nonnegative.")
    return values


def scalar_weights(
    sim: SimSnap, field: str, *, mass: np.ndarray | None = None, readonly: bool = False, borrow_single: bool = False
) -> tuple[np.ndarray, Any]:
    """Resolve a and h for nonnegative weights. Read-only consumers can borrow compatible fields."""
    if field == "mass":
        if mass is None:
            mass = gas_scalar(sim, field, "Msol", readonly=readonly, borrow_single=borrow_single)
        return mass, units.Unit("Msol")
    with sim.lazy_derive_off:
        array = sim[field]
    unit = physical_unit(array.units) if units.has_unit(array) else "1"
    return gas_scalar(sim, array, unit, role=field, readonly=readonly, borrow_single=borrow_single), unit


def _ratio(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    return np.divide(numerator, denominator, out=np.full(numerator.shape, np.nan), where=denominator > 0)


def gas_volume(sim: SimSnap) -> np.ndarray:
    """Physical volumes m/rho in cm³, retaining the active particle order."""
    if len(sim.gas) != len(sim):
        raise ValueError("Select gas particles before measuring gas volumes.")
    mass = gas_scalar(sim, "mass", "g")
    density = gas_scalar(sim, "rho", "g cm^-3", positive=True)
    return mass / density


def _read(
    sim: SimSnap,
    name: str,
    target: str | None,
    *,
    allow_missing: bool = False,
    readonly: bool = False,
    borrow_single: bool = False,
) -> tuple[np.ndarray, Any]:
    with sim.lazy_derive_off:
        array = sim[name]
    raw = np.asarray(array)
    if raw.shape[:1] != (len(sim),) or raw.dtype.kind not in "iuf":
        raise ValueError(f"{name} must have one real scalar or array per particle.")
    source = array.units if units.has_unit(array) else units.Unit("1")
    if target is None:
        target = {"mass": "Msol", "rho": "Msol kpc^-3", "vel": "km s^-1", "pos": "kpc"}.get(name)
    unit = physical_unit(source) if target is None else units.Unit(target)
    scale = source.ratio(unit, **sim.conversion_context())
    if readonly:
        values = _readonly_column(raw, scale, borrow_single=borrow_single)
    else:
        values = np.asarray(raw, dtype=float) * scale
    if not allow_missing and not np.isfinite(values).all():
        raise ValueError(f"{name} must be finite.")
    return values, unit


def coordinates(sim: SimSnap, box_size: Any) -> tuple[np.ndarray, float]:
    """Native coordinates for distance comparisons and a conversion to physical kpc."""
    pos = sim["pos"]
    scale = pos.units.ratio("kpc", **sim.conversion_context())
    xyz = np.asarray(pos, dtype=float)
    if xyz.shape != (len(sim), 3) or not np.isfinite(xyz).all():
        raise ValueError("Positions must be finite three-vectors.")
    if box_size is not None:
        length = _box_length(box_size)
        xyz = xyz % length
        # A tiny negative coordinate can round all the way up to the box edge.
        xyz[xyz == length] = 0
    return xyz, scale


def shell_radii(sim: SimSnap) -> np.ndarray:
    """Use the exact r field that determines shell membership, in position units."""
    if not len(sim):
        return np.empty(0)
    pos = sim["pos"]
    radial = sim["r"]
    radius = gas_scalar(sim, radial, pos.units, role="Radial positions")
    # Recomputing a float32 norm in float64 can move a boundary particle
    # into a different shell. Use the norm only to reject unrelated r fields.
    precision = float(np.finfo(float).eps)
    for array in (pos, radial):
        if array.dtype.kind == "f":
            precision = max(precision, float(np.finfo(array.dtype).eps))
    expected = np.linalg.norm(np.asarray(pos, dtype=float), axis=1)
    if not np.allclose(radius, expected, rtol=4 * precision, atol=0):
        raise ValueError("Spherical shells require r to match the distance computed from particle positions.")
    return radius


def particle_column(sim: SimSnap, name: str) -> Any:
    """Convert physical units, keeping dimensionless integer targets and companions exact."""
    from pynbody.array import SimArray

    with sim.lazy_derive_off:
        column = sim[name]
    if column.dtype.kind in "iu" and (not units.has_unit(column) or column.units == units.Unit("1")):
        return column
    values, unit = _read(sim, name, None, allow_missing=True)
    return SimArray(values, unit)
