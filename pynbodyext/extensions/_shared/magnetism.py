"""Magnetic diagnostics in the active physical frame."""

import numpy as np
from pynbody import units
from pynbody.snapshot import SimSnap

from pynbodyext.kernels.gas import GAUSS as _GAUSS
from pynbodyext.util._particle_fields import stored_field

_TO_GAUSS = {"G": 1.0, "mG": 1e-3, "uG": 1e-6, "nG": 1e-9, "T": 1e4}


def _vector(sim: SimSnap, field: str, unit: str, *, magnetic_unit: str | None = None) -> np.ndarray:
    """Read a physical three-vector, requiring a scale for raw magnetic data."""
    array = stored_field(sim, field)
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
