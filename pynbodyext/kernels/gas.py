"""Gas-phase cuts, particle counts and source-frame energy conversions."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from pynbody import units

from pynbodyext.util._particle_fields import gas_scalar, gas_volume
from pynbodyext.util.arrays import increasing_edges as _boundaries, scalar_in_units as _scalar

if TYPE_CHECKING:
    from pynbody.snapshot import SimSnap


_THOMSON_CM2 = 6.6524587321e-25  # CODATA 2018
_C_CGS = units.c.in_units("cm s^-1")
_Y_PER_K = units.k.in_units("erg K^-1") / (units.m_e.in_units("g") * _C_CGS**2)


def _band_power(sim: SimSnap, params: Any, volume: np.ndarray, em: np.ndarray | None) -> np.ndarray:
    """Particle luminosities in erg/s for the supplied source-frame band."""
    if params.xray_coefficient_field is not None:
        assert em is not None
        return em * gas_scalar(sim, params.xray_coefficient_field, "erg cm^3 s^-1")
    return volume * gas_scalar(sim, params.emissivity_field, "erg s^-1 cm^-3")


def temperature_cuts(values: Any) -> np.ndarray:
    cuts = _boundaries(values, "temperature_cuts")
    if cuts.size and cuts[0] <= 0:
        raise ValueError("temperature_cuts must be positive.")
    return cuts


def _nuclei(sim: SimSnap, params: Any) -> np.ndarray:
    if params.number_field is not None:
        return gas_scalar(sim, params.number_field, "cm^-3") * gas_volume(sim)

    def fraction(field: str) -> np.ndarray:
        values = gas_scalar(sim, field, "1")
        if np.any(values > 1):
            raise ValueError(f"{field} must be a fraction in [0, 1].")
        return values

    mass = _scalar(params.atomic_mass, "g", "atomic_mass")
    if mass <= 0:
        raise ValueError("atomic_mass must be positive.")
    count = gas_scalar(sim, "mass", "g") * fraction(params.element_field) / mass
    if params.ion_fraction_field is not None:
        count *= fraction(params.ion_fraction_field)
    return count
