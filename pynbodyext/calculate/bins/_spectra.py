"""Channel integration for particle projections and finite sightlines."""

from collections.abc import Callable
from typing import Any

import numpy as np
from pynbody import units
from pynbody.snapshot import SimSnap
from scipy.special import ndtr

from pynbodyext.calculate.bins.axes import BinAxis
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


def _native_broadener() -> Callable[..., np.ndarray] | None:
    """Older binaries and source-only installations retain the SciPy path."""
    try:
        from pynbodyext import _native
    except ImportError:
        return None
    if hasattr(_native, "ppv_broaden_columns"):
        return _native.ppv_broaden_columns
    legacy = getattr(_native, "ppv_broaden", None)
    if legacy is None:
        return None

    def promote(edges: np.ndarray, v: np.ndarray, sigma: np.ndarray, w: np.ndarray, *args: Any) -> np.ndarray:
        return legacy(edges, np.asarray(v, dtype=float), sigma, np.asarray(w, dtype=float), *args)

    return promote


def _spectral_sum(
    edges: np.ndarray, velocity: np.ndarray, sigma: np.ndarray, weights: np.ndarray, pixels: np.ndarray, size: int
) -> np.ndarray:
    """Integrate each particle's line over each channel, keeping finite-window losses."""
    broaden = _native_broadener()
    if (
        broaden is not None
        and pixels.dtype == np.intp
        and pixels.flags.aligned
        and all(array.dtype == np.float64 and array.flags.aligned for array in (edges, sigma))
        and all(array.dtype in (np.float32, np.float64) and array.flags.aligned for array in (velocity, weights))
    ):
        return broaden(edges, velocity, sigma, weights, pixels, size, ndtr)
    return _spectral_sum_python(
        edges, np.asarray(velocity, dtype=float), sigma, np.asarray(weights, dtype=float), pixels, size
    )


def _spectral_sum_python(
    edges: np.ndarray, velocity: np.ndarray, sigma: np.ndarray, weights: np.ndarray, pixels: np.ndarray, size: int
) -> np.ndarray:
    axis = BinAxis("velocity", "velocity", edges[:-1], edges[1:])
    out = np.zeros((size, axis.nbins))
    inside_grid = pixels >= 0
    sharp = np.flatnonzero(inside_grid & (sigma == 0))
    if sharp.size:
        channel, inside = axis.assign(velocity[sharp])
        index = sharp[inside]
        np.add.at(out, (pixels[index], channel[inside]), weights[index])
    broad = np.flatnonzero(inside_grid & (sigma > 0))
    # Keep temporary CDF arrays bounded even for a large particle selection.
    step = max(1, 262144 // len(edges))
    for start in range(0, len(broad), step):
        index = broad[start : start + step]
        offset = (edges - velocity[index, None]) / sigma[index, None]
        lo, hi = offset[:, :-1], offset[:, 1:]
        # Integrate the upper tail using the reflected CDF to avoid cancellation near 1.
        sign = np.where(lo > 0, -1.0, 1.0)
        fraction = sign * (ndtr(sign * hi) - ndtr(sign * lo))
        np.add.at(out, pixels[index], weights[index, None] * fraction)
    if not np.isfinite(out).all():
        raise ValueError("Channel sums must be finite.")
    return out
