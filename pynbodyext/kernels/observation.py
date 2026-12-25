"""Flat-universe survey paths and flux measurements for a present-day observer."""

from collections.abc import Mapping
from typing import Any

import numpy as np
from pynbody import units
from pynbody.snapshot import SimSnap
from scipy.integrate import quad

from pynbodyext.util.arrays import scalar_in_units as _scalar

_C = units.c.in_units("km s^-1")


def _background(cosmology: Any) -> tuple[float, float]:
    p = cosmology.properties if isinstance(cosmology, SimSnap) else cosmology
    keys = ("h", "omegaM0", "omegaL0")
    if not isinstance(p, Mapping) or any(k not in p for k in keys):
        raise ValueError("Provide h, omegaM0 and omegaL0 in a snapshot or mapping.")
    h, m, v = (_scalar(p[k], "1", k) for k in keys)
    if h <= 0 or min(m, v) < 0 or m > 1 or not np.isclose(m + v, 1.0, atol=1e-8, rtol=0):
        raise ValueError("Require positive h and a flat matter and cosmological constant background.")
    return h, m


def _distance(start: float, stop: float, background: tuple[float, float]) -> float:
    """Radial comoving separation in Mpc, including for close redshift pairs."""
    h, m = background
    return _C / (100 * h) * quad(lambda z: 1 / np.sqrt(m * (1 + z) ** 3 + 1 - m), start, stop)[0]


def _positive(value: Any, unit: str, name: str) -> float:
    number = _scalar(value, unit, name)
    if number <= 0:
        raise ValueError(f"{name} must be positive.")
    return number
