"""Shared scalar, unit and weight checks for particle measurements."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from pynbody import units

from pynbodyext.util.arrays import physical_unit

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
