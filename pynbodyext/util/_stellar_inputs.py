"""Read stellar ages, formed masses and calibrated photometric fields."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
from pynbody import units

from pynbodyext.util._particle_fields import gas_scalar, particle_field, stored_field
from pynbodyext.util.arrays import quantity_scale, required_array

if TYPE_CHECKING:
    from collections.abc import Iterator

    from pynbody.snapshot import SimSnap


def _time(value: Any, label: str) -> float:
    raw = np.asarray(value)
    if raw.shape or raw.dtype.kind not in "iuf" or not np.isfinite(raw) or value <= 0:
        raise ValueError(f"{label} must be a positive finite time.")
    return float(value)


def _birth_times(stars: SimSnap, field: str) -> np.ndarray:
    try:
        return gas_scalar(stars, field, "Gyr", signed=True)
    except KeyError:
        if field != "tform":
            raise
    # Match the Pynbody tform conversion, excluding nonpositive scale
    # factors before the cosmology calculation (e.g. wind particles).
    scale = gas_scalar(stars, "aform", "1", signed=True)
    valid = scale > 0
    time = np.full(len(stars), -1.0)
    if valid.any():
        from pynbody.analysis import cosmology

        # Pynbody may interpolate long redshift arrays. One scalar call
        # per distinct epoch keeps membership independent of sample size.
        epochs, inverse = np.unique(scale[valid], return_inverse=True)
        ages = np.fromiter(
            (cosmology.age(stars, z=1.0 / float(a) - 1.0, unit="Gyr") for a in epochs), dtype=float, count=len(epochs)
        )
        time[valid] = ages[inverse]
    if not np.isfinite(time).all():
        raise ValueError("Nonfinite tform derived from aform.")
    return time


class _Population(NamedTuple):
    now: float
    birth: np.ndarray
    formed: np.ndarray
    msol_per_unit: float

    def in_msol(self) -> tuple[float, np.ndarray, np.ndarray]:
        """Convert individual masses for measurements defined per particle."""
        return self.now, self.birth, self.formed * self.msol_per_unit


def _population(stars: SimSnap, now: Any, time_field: str, mass_field: str) -> _Population:
    """Keep the common mass scale available for grouped reductions."""
    if now is None:
        stamp = required_array(stars.properties.get("time"), "Observation time")
        if not (units.has_units(stamp) or units.is_unit(stamp)):
            raise ValueError("Supply now or a snapshot time with units.")
        now = stamp.in_units("Gyr", **stars.conversion_context())
    now = _time(now, "Observation time")
    if not len(stars):
        return _Population(now, np.empty(0), np.empty(0), 1.0)
    birth = _birth_times(stars, time_field)
    if np.any(birth > np.nextafter(now, np.inf)):
        raise ValueError(f"{time_field} exceeds the observation time.")
    source = particle_field(stars, mass_field)
    factor = quantity_scale(source, "Msol", **stars.conversion_context())
    formed = gas_scalar(stars, source, None, role=mass_field)
    if not np.isfinite(formed.max() * factor):
        raise ValueError(f"{mass_field} values must be finite.")
    return _Population(now, np.minimum(birth, now), formed, factor)


def band_columns(sim: SimSnap, fields: tuple[str, ...], magnitudes: bool) -> tuple[Iterator[np.ndarray], Any]:
    """Stream one physical column at a time in the first band's units."""
    target: Any = "1"
    first = None if magnitudes else stored_field(sim, fields[0])
    if first is not None and units.has_unit(first):
        target = first.units
    columns = (
        gas_scalar(sim, first if i == 0 and first is not None else name, target, signed=magnitudes, role=name)
        for i, name in enumerate(fields)
    )
    return columns, target
