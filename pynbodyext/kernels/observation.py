"""Flat-universe survey paths and flux measurements for a present-day observer."""

from typing import Any

import numpy as np
from pynbody import units
from scipy.integrate import quad

from pynbodyext.util.arrays import scalar_in_units as _scalar

_C = units.c.in_units("km s^-1")


def source_redshift(value: Any) -> float:
    """Read a finite nonnegative source redshift in physical dimensionless units.

    Parameters
    ----------
    value : scalar
        Redshift relative to the present observer, optionally with a unit.

    Returns
    -------
    float
        Redshift after converting any dimensionless scale.

    Notes
    -----
    Zero denotes a local source. Missing values and dimensionful inputs
    cannot calibrate an observed band or a distance.

    Examples
    --------
    >>> from pynbody.array import SimArray
    >>> from pynbodyext.kernels.observation import source_redshift
    >>> assert source_redshift(SimArray(1.0, "0.1")) == 0.1
    """
    z = _scalar(value, "1", "redshift")
    if z < 0:
        raise ValueError("redshift must be finite and nonnegative.")
    return z


def _distance(start: float, stop: float, background: tuple[float, float]) -> float:
    """Radial comoving separation in Mpc, including for close redshift pairs."""
    h, m = background
    return _C / (100 * h) * quad(lambda z: 1 / np.sqrt(m * (1 + z) ** 3 + 1 - m), start, stop)[0]


def _positive(value: Any, unit: str, name: str) -> float:
    number = _scalar(value, unit, name)
    if number <= 0:
        raise ValueError(f"{name} must be positive.")
    return number
