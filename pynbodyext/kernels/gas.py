"""Gas-phase cuts and physical constants."""

from __future__ import annotations

from typing import Any

import numpy as np
from pynbody import units

from pynbodyext.util.arrays import _boundary_values, increasing_edges as _boundaries, scalar_in_units

GAUSS = "g^1/2 cm^-1/2 s^-1"
_THOMSON_CM2 = 6.6524587321e-25  # CODATA 2018
_C_CGS = units.c.in_units("cm s^-1")
_Y_PER_K = units.k.in_units("erg K^-1") / (units.m_e.in_units("g") * _C_CGS**2)


def kelvin_cuts(values: Any) -> tuple[float, ...]:
    """Freeze phase boundaries from quantities or bare temperatures in kelvin."""
    values = _boundary_values(values, "temperature_cuts")
    if units.has_units(values):
        values = values.in_units("K")
    if np.ndim(values) != 1:
        raise ValueError("temperature_cuts must be a one-dimensional sequence.")
    return tuple(scalar_in_units(c, "K", "temperature_cuts") for c in values)


def temperature_cuts(values: Any) -> np.ndarray:
    cuts = _boundaries(values, "temperature_cuts")
    if cuts.size and cuts[0] <= 0:
        raise ValueError("temperature_cuts must be positive.")
    return cuts
