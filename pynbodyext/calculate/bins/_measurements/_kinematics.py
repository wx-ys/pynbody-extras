"""Projected velocity moments on live particle membership."""

from typing import TYPE_CHECKING, Any

import numpy as np
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap

from pynbodyext.calculate.bins._projection import _grid
from pynbodyext.calculate.bins.statistics import Dispersion, Mean
from pynbodyext.kernels.kinematics import _SPEED, _finite_scalar, _maps
from pynbodyext.util._particle_fields import gas_scalar, scalar_weights

if TYPE_CHECKING:
    from pynbodyext.calculate.bins.result import BinNDResult


def _weights(sim: SimSnap, field: str, band: str | None) -> tuple[np.ndarray, Any]:
    if band is not None:
        if len(sim.star) != len(sim):
            raise ValueError("Select stars before requesting a photometric band.")
        # The caller explicitly requests the stellar population model or
        # supplies a precomputed band magnitude in the normal Pynbody field.
        mag = sim[band + "_mag"]
        if mag.shape != (len(sim),) or np.asarray(mag).dtype.kind not in "iuf" or not np.isfinite(mag).all():
            raise ValueError("A finite magnitude per star is required.")
        with np.errstate(over="ignore"):
            weights = 10.0 ** (-0.4 * np.asarray(mag, dtype=float))
        if not np.isfinite(weights).all():
            raise ValueError("Band luminosities must be finite.")
        return weights, "1"
    return scalar_weights(sim, field)


def measure(
    sim: SimSnap, bins: "BinNDResult", weight_field: str, band: str | None, systemic_velocity: float
) -> dict[str, Any]:
    """Reduce the selected particles once, preserving centred LOS dispersion."""
    systemic = _finite_scalar(systemic_velocity, "systemic_velocity")
    weights, unit = _weights(sim, weight_field, band)
    result, group = _grid(sim, bins)
    velocities = gas_scalar(sim, "v" + result["los_axis"], _SPEED, signed=True) - systemic
    inside = group >= 0
    pixels, f, v = group[inside], weights[inside], velocities[inside]
    size, shape = bins.nbins, bins.shape_bins
    weight = np.bincount(pixels, weights=f, minlength=size).reshape(shape).astype(float, copy=False)
    mean = Mean("mean").vectorized_call(v, pixels, f, size)
    sigma = Dispersion("disp").vectorized_call(v, pixels, f, size)
    result.update(
        count=np.bincount(pixels, minlength=size).reshape(shape),
        weight=SimArray(weight, unit),
        systemic_velocity=SimArray(systemic, _SPEED),
        band=band,
        weight_field=weight_field if band is None else None,
    )
    return _maps(result, mean.reshape(shape), sigma.reshape(shape))
