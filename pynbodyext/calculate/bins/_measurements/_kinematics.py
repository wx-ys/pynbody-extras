"""Projected velocity moments on live particle membership."""

from typing import TYPE_CHECKING, Any

import numpy as np
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap

from pynbodyext.calculate.bins._projection import _grid
from pynbodyext.kernels.kinematics import _SPEED, _finite_scalar, _maps
from pynbodyext.kernels.moments import grouped_dispersion, grouped_mean
from pynbodyext.util import deps
from pynbodyext.util._particle_fields import gas_scalar, scalar_weights

if TYPE_CHECKING:
    from pynbodyext.calculate.bins._particle_inputs import ParticleInputs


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
    return scalar_weights(sim, field, readonly=True, borrow_single=True)


def _moments(
    bins: "ParticleInputs", group: np.ndarray, weights: np.ndarray, speeds: np.ndarray, systemic: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rows, offsets = bins.model.bin_data, bins.model.bin_indptr
    native = deps._native_symbol("projected_moments")
    if (
        native is not None
        and rows is not None
        and offsets is not None
        and rows.dtype == offsets.dtype == np.intp
        and all(a.flags.aligned for a in (rows, offsets, weights, speeds))
    ):
        reduced = native(rows, offsets, weights, speeds, systemic)
        if reduced is not None:
            weight, mean, sigma = reduced
            return np.diff(offsets), weight, mean, sigma
    inside = group >= 0
    pixels = group[inside]
    f = np.asarray(weights[inside], dtype=float)
    v = np.asarray(speeds[inside], dtype=float) - systemic
    size = bins.nbins
    return (
        np.bincount(pixels, minlength=size),
        np.bincount(pixels, weights=f, minlength=size).astype(float, copy=False),
        grouped_mean(v, pixels, f, size),
        grouped_dispersion(v, pixels, f, size),
    )


def measure(
    sim: SimSnap, bins: "ParticleInputs", weight_field: str, band: str | None, systemic_velocity: float
) -> dict[str, Any]:
    """Reduce the selected particles once, preserving centred LOS dispersion."""
    systemic = _finite_scalar(systemic_velocity, "systemic_velocity")
    weights, unit = _weights(sim, weight_field, band)
    result, group = _grid(sim, bins)
    speeds = gas_scalar(sim, "v" + result["los_axis"], _SPEED, signed=True, readonly=True, borrow_single=True)
    count, weight, mean, sigma = _moments(bins, group, weights, speeds, systemic)
    shape = bins.shape_bins
    result.update(
        count=count.reshape(shape),
        weight=SimArray(weight.reshape(shape), unit),
        systemic_velocity=SimArray(systemic, _SPEED),
        band=band,
        weight_field=weight_field if band is None else None,
    )
    return _maps(result, mean.reshape(shape), sigma.reshape(shape))
