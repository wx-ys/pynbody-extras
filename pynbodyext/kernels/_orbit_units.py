"""Physical units and finite array checks shared by potential fits and test-particle orbits."""

from collections.abc import Callable
from typing import Any

import numpy as np
from pynbody import units

from pynbodyext.util.arrays import array_unit_context, scaled_values
from pynbodyext.util.deps import _native_symbol, native_import_error

Field = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]

SPEED = "km s^-1"
ENERGY = "km^2 s^-2"
ACCELERATION = "km^2 s^-2 kpc^-1"
FREQUENCY = "km s^-1 kpc^-1"
MOMENTUM = "kpc km s^-1"
TIME = "Myr"
# One km/s travels this many kpc per Myr.
KPC_PER_MYR = units.Unit(FREQUENCY).ratio("Myr^-1")
GRAVITY = units.G.in_units("kpc km^2 s^-2 Msol^-1")


def operation(name: str, backend: str) -> Any:
    """Choose numerical acceleration once per compiled component."""
    if backend not in ("auto", "native", "numpy"):
        raise ValueError("backend must be auto, native or numpy.")
    if backend == "numpy":
        return None
    result = _native_symbol(name)
    if result is None and backend == "native":
        raise ImportError(f"Rebuild the native extension for {name}.") from native_import_error()
    return result


def physical(value: Any, unit: str, name: str, context: dict[str, float] | None = None) -> np.ndarray:
    """Accept bare quantities in declared units, promoting before cosmological conversions."""
    if np.ma.is_masked(value):
        raise ValueError(f"{name} cannot contain masked values.")
    if context is None:
        context = {}
    source = array_unit_context(value, context)
    raw = np.asarray(source)
    if raw.dtype.kind not in "iuf":
        raise ValueError(f"{name} must contain real numbers.")
    values = raw.astype(float, copy=False)
    if units.has_unit(source):
        values = scaled_values(values, source.units.ratio(unit, **context))
    if not np.isfinite(values).all():
        raise ValueError(f"{name} must contain finite values in {unit}.")
    return values


def vectors(value: Any, unit: str, name: str, context: dict[str, float] | None = None) -> np.ndarray:
    """Validate Cartesian coordinates without flattening batch dimensions."""
    array = physical(value, unit, name, context)
    if array.shape[-1:] != (3,):
        raise ValueError(f"Expected {name} with shape (..., 3).")
    return array
