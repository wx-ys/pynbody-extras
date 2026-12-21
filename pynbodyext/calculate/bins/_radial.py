"""Particle field and radial membership checks shared by bin queries and scientific properties."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from pynbody import units

from pynbodyext.util.arrays import physical_unit

from .model import BinResultModel

if TYPE_CHECKING:
    from pynbody.array import SimArray
    from pynbody.snapshot import SimSnap

    from .result import BinNDResult


def check_integer(value: Any, name: str, minimum: int = 1) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer of at least {minimum}.")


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


def _enclosed(radius: np.ndarray, mass: np.ndarray, limits: np.ndarray) -> np.ndarray:
    """Mass strictly inside each radius, including matter below the first shell."""
    # Sort the small set of apertures instead of the particle catalogue.
    unique, index = np.unique(limits.ravel(), return_inverse=True)
    groups = np.searchsorted(unique, radius, side="right")
    cumulative = np.bincount(groups, weights=mass, minlength=unique.size).astype(float, copy=False).cumsum()
    return cumulative[index].reshape(limits.shape)


def _ratio(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    return np.divide(numerator, denominator, out=np.full(numerator.shape, np.nan), where=denominator > 0)


def _radial_groups(sim: SimSnap, bins: BinNDResult) -> np.ndarray:
    """Return the existing radial assignment after checking its frame and units."""
    if (
        not isinstance(getattr(bins, "model", None), BinResultModel)
        or bins.ndim != 1
        or bins.axes[0].prop not in ("r", "rxy")
    ):
        raise ValueError("bins must be a single radial axis over r or rxy.")
    groups = bins.model.particle_bin
    if bins.sim is not sim or groups is None:
        raise ValueError("bins must use the same particle view. Select the target with component.")
    # Explicit edges are interpreted numerically by the radial axis.
    # The original spec still carries any units the caller supplied.
    spec = bins.model.calculator.axes_specs[0]
    radial_units = getattr(bins.mins, "units", None)
    if radial_units is None:
        raise ValueError("Radial bins must have length units.")
    for name in ("edges", "lows", "highs"):
        bounds = getattr(spec, name)
        if units.has_units(bounds) and bounds.units != radial_units:
            raise ValueError(f"Explicit {name} must use the radial field's current units ({radial_units}).")
    return groups
