"""Integrate spectral channels on explicit velocity and weight arrays."""

from collections.abc import Callable

import numpy as np
from scipy.special import ndtr

from pynbodyext.kernels.intervals import SampleAxis


def _native_broadener() -> Callable[..., np.ndarray] | None:
    """Use the column kernel when the native implementation is available."""
    try:
        from pynbodyext import _native
    except ImportError:
        return None
    return getattr(_native, "ppv_broaden_columns", None)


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
    axis = SampleAxis(edges)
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
