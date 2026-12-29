"""Physical units and finite array checks shared by potential fits and test-particle orbits."""

from collections.abc import Callable
from typing import Any

import numpy as np
from pynbody import units

from pynbodyext.util.arrays import array_unit_context, scaled_values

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


def physical(value: Any, unit: str, name: str, context: dict[str, float] | None = None) -> np.ndarray:
    """Read finite physical values, promoting before cosmological conversions.

    Bare values already use the declared unit. For unit-bearing data combine
    the source unit ratio with the supplied snapshot context. Return a float
    array of the original shape, which may share memory with the input.
    """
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
    """Convert physical vectors of shape (..., 3) without flattening batch dimensions."""
    array = physical(value, unit, name, context)
    if array.shape[-1:] != (3,):
        raise ValueError(f"Expected {name} with shape (..., 3).")
    return array
