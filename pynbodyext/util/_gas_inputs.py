"""Source frame luminosity and particle counts from gas fields in physical units."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from pynbodyext.util._particle_fields import gas_scalar, gas_volume
from pynbodyext.util.arrays import scalar_in_units as _scalar

if TYPE_CHECKING:
    from pynbody.snapshot import SimSnap


def _band_power(
    sim: SimSnap,
    volume: np.ndarray,
    em: np.ndarray | None,
    *,
    xray_coefficient_field: str | None,
    emissivity_field: str | None,
) -> np.ndarray:
    """Particle luminosities in erg/s for the supplied source-frame band."""
    if xray_coefficient_field is not None:
        assert em is not None
        return em * gas_scalar(sim, xray_coefficient_field, "erg cm^3 s^-1")
    assert emissivity_field is not None
    return volume * gas_scalar(sim, emissivity_field, "erg s^-1 cm^-3")


def _nuclei(
    sim: SimSnap,
    *,
    number_field: str | None,
    element_field: str | None,
    atomic_mass: Any,
    ion_fraction_field: str | None,
) -> np.ndarray:
    if number_field is not None:
        return gas_scalar(sim, number_field, "cm^-3") * gas_volume(sim)

    def fraction(field: str) -> np.ndarray:
        values = gas_scalar(sim, field, "1")
        if np.any(values > 1):
            raise ValueError(f"{field} must be a fraction in [0, 1].")
        return values

    mass = _scalar(atomic_mass, "g", "atomic_mass")
    if mass <= 0:
        raise ValueError("atomic_mass must be positive.")
    assert element_field is not None
    count = gas_scalar(sim, "mass", "g") * fraction(element_field) / mass
    if ion_fraction_field is not None:
        count *= fraction(ion_fraction_field)
    return count
