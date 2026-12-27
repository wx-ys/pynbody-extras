"""Source frame luminosity and particle counts from gas fields in physical units."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from pynbodyext.util._particle_fields import check_field_names, gas_scalar, gas_volume
from pynbodyext.util.arrays import scalar_in_units as _scalar

if TYPE_CHECKING:
    from pynbody.array import SimArray
    from pynbody.snapshot import SimSnap


def check_band_fields(coefficient: str | None, emissivity: str | None) -> None:
    """Choose one source of band power, or none for non-emission observables."""
    if coefficient is not None and emissivity is not None:
        raise ValueError("Specify only one of xray_coefficient_field and emissivity_field.")
    check_field_names(*(key for key in (coefficient, emissivity) if key is not None))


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
    number_field: str | SimArray | None,
    element_field: str | None,
    atomic_mass: Any,
    ion_fraction_field: str | SimArray | None,
) -> np.ndarray:
    if number_field is not None:
        return gas_scalar(sim, number_field, "cm^-3") * gas_volume(sim)

    def fraction(field: str | SimArray) -> np.ndarray:
        values = gas_scalar(sim, field, "1")
        if np.any(values > 1):
            name = field if isinstance(field, str) else "ion_fraction_field"
            raise ValueError(f"{name} must be a fraction in [0, 1].")
        return values

    mass = _scalar(atomic_mass, "g", "atomic_mass")
    if mass <= 0:
        raise ValueError("atomic_mass must be positive.")
    assert element_field is not None
    count = gas_scalar(sim, "mass", "g") * fraction(element_field) / mass
    if ion_fraction_field is not None:
        count *= fraction(ion_fraction_field)
    return count
