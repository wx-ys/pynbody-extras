"""Magnetic diagnostics in the active physical frame."""

from typing import Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap

from pynbodyext.calculate import Param, PropertyBase

from ._gas import gas_scalar

__all__ = ["MagneticDiagnostics"]

# Gaussian cgs without registering new units or changing the meaning of units.G.
_GAUSS = "g^1/2 cm^-1/2 s^-1"
_TO_GAUSS = {"G": 1.0, "mG": 1e-3, "uG": 1e-6, "nG": 1e-9, "T": 1e4}


def _vector(sim: SimSnap, field: str, unit: str, *, magnetic_unit: str | None = None) -> np.ndarray:
    """Read a physical three-vector, requiring a scale for raw magnetic data."""
    with sim.lazy_derive_off:
        array = sim[field]
    if array.shape != (len(sim), 3) or np.asarray(array).dtype.kind not in "iuf":
        raise ValueError(f"{field} must contain one real three-vector per particle.")
    scale = 1.0
    if magnetic_unit is not None:
        if magnetic_unit not in _TO_GAUSS or (units.has_unit(array) and not array.units.is_dimensionless()):
            raise ValueError("Use magnetic_unit G, mG, uG, nG or T only with raw magnetic fields.")
        scale = _TO_GAUSS[magnetic_unit]
        unit = "1"
    elif unit == _GAUSS and (not units.has_unit(array) or array.units.is_dimensionless()):
        raise ValueError("Raw magnetic fields require an explicit magnetic_unit.")
    if units.has_unit(array) or unit != "1":
        scale *= array.units.ratio(unit, **sim.conversion_context())
    values = np.asarray(array, dtype=float) * scale
    if not np.isfinite(values).all():
        raise ValueError(f"{field} must be finite.")
    return values


@PropertyBase.dataclass
class MagneticDiagnostics(PropertyBase[dict[str, SimArray]]):
    """Compute gas magnetic pressure, plasma beta, Alfvén speed and Mach number.

    Supply a Gaussian cgs vector field convertible to g^1/2 cm^-1/2 s^-1,
    or a raw physical field with explicit magnetic_unit (G, mG, uG, nG, T).
    Convert comoving or rescaled code fields before use. No global units are
    registered. The pressure field must be thermal pressure. The speed uses
    the current velocity frame. Zero fields have zero pressure and Alfvén
    speed, with both ratios undefined (NaN).
    """

    signature_name = "pynbodyext.properties.MagneticDiagnostics"

    magnetic_field: str = Param.static(default="B")
    pressure_field: str = Param.static(default="p", kw_only=True)
    magnetic_unit: str | None = Param.static(default=None, kw_only=True)

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, SimArray]:
        if len(sim.gas) != len(sim):
            raise ValueError("Select gas before measuring magnetic fields.")
        field = _vector(sim, params.magnetic_field, _GAUSS, magnetic_unit=params.magnetic_unit)
        thermal = gas_scalar(sim, params.pressure_field, "erg cm^-3")
        density = gas_scalar(sim, "rho", "g cm^-3", positive=True)
        speed = np.linalg.norm(_vector(sim, "vel", "km s^-1"), axis=1)
        pressure = np.einsum("ij,ij->i", field, field) / (8 * np.pi)
        alfven = np.sqrt(2 * pressure / density) / 1e5
        beta = np.divide(thermal, pressure, where=pressure > 0, out=np.full(len(sim), np.nan))
        mach = np.divide(speed, alfven, where=alfven > 0, out=np.full(len(sim), np.nan))
        return {
            "magnetic_pressure": SimArray(pressure, "erg cm^-3"),
            "plasma_beta": SimArray(beta, "1"),
            "alfven_speed": SimArray(alfven, "km s^-1"),
            "alfven_mach": SimArray(mach, "1"),
        }
