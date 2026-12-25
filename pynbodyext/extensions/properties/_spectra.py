"""Read thermal and instrumental line widths from the particle selection."""

from typing import Any

import numpy as np
from pynbody import units
from pynbody.snapshot import SimSnap

from pynbodyext.util._particle_fields import gas_scalar
from pynbodyext.util.arrays import increasing_edges as _boundaries, scalar_in_units as _scalar

_SPEED = "km s^-1"


def _velocity_edges(values: Any) -> np.ndarray:
    edges = _boundaries(values, "velocity_edges")
    if len(edges) < 2:
        raise ValueError("Supply at least two velocity_edges.")
    return edges


def _line_widths(sim: SimSnap, params: Any, thermal: bool) -> np.ndarray:
    sigma = _scalar(params.instrumental_sigma, _SPEED, "instrumental_sigma")
    if sigma < 0:
        raise ValueError("instrumental_sigma must be nonnegative.")
    if not thermal:
        return np.broadcast_to(sigma, (len(sim),))
    mass = _scalar(params.atomic_mass, "g", "atomic_mass")
    if mass <= 0:
        raise ValueError("atomic_mass must be positive.")
    temperature = gas_scalar(sim, params.temperature_field, "K", readonly=True)
    thermal_variance = units.k.in_units("g km^2 s^-2 K^-1") * temperature / mass
    if not np.isfinite(thermal_variance).all():
        raise ValueError("Thermal variances must be finite.")
    return np.hypot(sigma, np.sqrt(thermal_variance))
