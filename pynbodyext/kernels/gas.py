"""Gas-phase cuts and physical constants."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from pynbody import units

from pynbodyext.util.arrays import increasing_edges as _boundaries

if TYPE_CHECKING:
    import numpy as np

_THOMSON_CM2 = 6.6524587321e-25  # CODATA 2018
_C_CGS = units.c.in_units("cm s^-1")
_Y_PER_K = units.k.in_units("erg K^-1") / (units.m_e.in_units("g") * _C_CGS**2)


def temperature_cuts(values: Any) -> np.ndarray:
    cuts = _boundaries(values, "temperature_cuts")
    if cuts.size and cuts[0] <= 0:
        raise ValueError("temperature_cuts must be positive.")
    return cuts
