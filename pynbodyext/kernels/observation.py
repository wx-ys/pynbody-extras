"""Flat-universe survey paths and flux measurements for a present-day observer."""

from typing import Any

import numpy as np
from pynbody import units
from scipy.integrate import quad

from pynbodyext.util.arrays import scalar_in_units as _scalar

_C = units.c.in_units("km s^-1")


def _distance(start: float, stop: float, background: tuple[float, float]) -> float:
    """Radial comoving separation in Mpc, including for close redshift pairs."""
    h, m = background
    return _C / (100 * h) * quad(lambda z: 1 / np.sqrt(m * (1 + z) ** 3 + 1 - m), start, stop)[0]


def _positive(value: Any, unit: str, name: str) -> float:
    number = _scalar(value, unit, name)
    if number <= 0:
        raise ValueError(f"{name} must be positive.")
    return number
