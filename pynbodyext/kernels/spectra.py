"""Integrate spectral channels on explicit velocity and weight arrays."""

import math
from collections.abc import Callable
from fractions import Fraction

import numpy as np
from scipy.special import ndtr

from pynbodyext.kernels.intervals import SampleAxis
from pynbodyext.kernels.weighted_quantiles import grouped_percentiles


def _gap_side(
    coordinate: np.ndarray,
    density: np.ndarray,
    active: np.ndarray,
    areas: np.ndarray,
    split: int,
    level: int,
    edge_error: np.ndarray | None,
) -> bool | None:
    """Return True for a left endpoint, False for the right, None away from a jump."""
    left = (100 - level) * math.fsum(areas[:split])
    right = level * math.fsum(areas[split:])
    limit = 0.0
    if edge_error is not None:
        # At the gap the adjacent supports do not share an edge. Within
        # each support, equal neighbouring densities cancel at their join.
        stop = active[split]
        limit = (100 - level) * math.fsum(edge_error[:stop]) + level * math.fsum(edge_error[stop:])
    if abs(right - left) > limit + 4 * np.finfo(float).eps * (left + right):
        return None

    # Exact products of the represented values distinguish a true one-step
    # change in transmission from rounding in density * channel width.
    def integral(indices: np.ndarray) -> Fraction:
        return sum(
            (
                Fraction(float(density[i])) * (Fraction(float(coordinate[i + 1])) - Fraction(float(coordinate[i])))
                for i in indices
            ),
            Fraction(),
        )

    deficit = level * integral(active[split:]) - (100 - level) * integral(active[:split])
    return deficit <= float(limit)


def absorption_percentiles(
    velocity: np.ndarray, weights: np.ndarray, *, coordinate: np.ndarray | None = None, edge_precision: float = 0.0
) -> np.ndarray:
    """Locate the first 5, 50 and 95 percent crossings of an absorption profile.

    Parameters
    ----------
    velocity : ndarray
        Increasing velocity edges of the validated channels.
    weights : ndarray
        Nonnegative channel integrals, or density per unit coordinate when
        coordinate is supplied.
    coordinate : ndarray, optional
        Original wavelength or velocity edges for a piecewise constant density.
    edge_precision : float, default 0
        Relative uncertainty from storing or converting the coordinate edges.

    Returns
    -------
    ndarray
        Three interpolated velocities in the input velocity unit.

    Notes
    -----
    The coordinate is linear in velocity. Return NaN without absorption.
    A gap has no support. Use its first edge when the target coincides
    with a plateau to the precision of the integration coordinates.
    There is no correction for absorption outside the measured window.

    Examples
    --------
    Half the absorption precedes a gap between velocities one and four.

    >>> import numpy as np
    >>> from pynbodyext.kernels.spectra import absorption_percentiles
    >>> v = np.array([0.0, 1.0, 4.0, 5.0])
    >>> assert absorption_percentiles(v, np.array([1.0, 0.0, 1.0]))[1] == 1
    """
    if not np.isfinite(edge_precision) or not 0 <= edge_precision < 1:
        raise ValueError("Require a finite relative edge precision in [0, 1).")
    if weights.ndim != 1 or np.ma.is_masked(weights) or not np.all(np.isfinite(weights) & (weights >= 0)):
        raise ValueError("Require finite nonnegative channel weights without missing values.")
    for axis in (velocity, coordinate):
        if axis is None:
            continue
        if (
            axis.shape != (len(weights) + 1,)
            or np.ma.is_masked(axis)
            or not np.isfinite(axis).all()
            or not np.all(axis[1:] > axis[:-1])
        ):
            raise ValueError("Require increasing finite edges aligned with the channel weights.")
    active = np.flatnonzero(weights > 0)
    if not active.size:
        return np.full(3, np.nan)
    # Exact binary scaling leaves the cumulative fractions unchanged.
    exponent = int(np.frexp(weights[active].max())[1])
    density = np.ldexp(weights, -exponent)
    areas = density[active]
    if coordinate is not None:
        areas *= np.diff(coordinate)[active]
    levels = (5, 50, 95)
    k = np.asarray(
        grouped_percentiles(
            np.arange(len(active)), np.zeros(len(active), dtype=int), areas, 1, [(q, True) for q in levels]
        ),
        dtype=int,
    ).ravel()
    target = np.array(levels) * (math.fsum(areas) / 100)
    before = np.array([math.fsum(areas[:i]) for i in k])
    fraction = np.clip((target - before) / areas[k], 0, 1)
    start = active[k]
    result = velocity[start] + np.diff(velocity)[start] * fraction
    if coordinate is None or not np.any(np.diff(active) > 1):
        return result

    error = None
    if edge_precision:
        jump = np.diff(density, prepend=0.0, append=0.0)
        error = np.abs(coordinate * edge_precision * jump)
    for index, (level, channel) in enumerate(zip(levels, k, strict=True)):
        for split in (channel, channel + 1):
            if not 0 < split < len(active) or active[split] == active[split - 1] + 1:
                continue
            left = _gap_side(coordinate, density, active, areas, split, level, error)
            if left is not None:
                result[index] = velocity[active[split - 1] + 1 if left else active[split]]
                break
    return result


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
