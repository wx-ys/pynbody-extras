"""Annular geometry, orbital frequencies and planar velocity components."""

from typing import Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray

_SPEED = "km s^-1"
_FREQUENCY = "km s^-1 kpc^-1"


def validate_annuli(lo: np.ndarray, hi: np.ndarray) -> None:
    """Apply identical radial checks to live geometry and detached profiles."""
    if lo.ndim != 1 or lo.shape != hi.shape or not np.isfinite([lo, hi]).all() or np.any(lo < 0) or np.any(hi <= lo):
        raise ValueError("Require finite nonnegative radii and positive widths.")
    if np.any(lo[1:] < hi[:-1]):
        raise ValueError("Radial bins must be ordered and must not overlap.")


def _array(values: Any, unit: str) -> np.ndarray:
    if units.has_unit(values):
        values = values.in_units(unit)
    raw = np.asarray(values)
    if raw.ndim != 1 or raw.dtype.kind not in "iuf":
        raise ValueError(f"Expected a vector of real values in {unit}.")
    return raw.astype(float, copy=False)


def _frequencies(radius: np.ndarray, speed: np.ndarray, gaps: np.ndarray | None = None) -> dict[str, SimArray]:
    if not radius.size or np.any(radius <= 0) or np.any(np.diff(radius) <= 0) or not np.isfinite(radius).all():
        raise ValueError("Circular orbit radii must be positive, strictly increasing and finite.")
    if speed.shape != radius.shape or np.any(speed < 0) or np.isinf(speed).any():
        raise ValueError("Supply a nonnegative circular speed or NaN for each radius.")
    omega = speed / radius
    # kappa² = 2 Omega² (1 + d ln(v_c) / d ln(R)). Keep gaps and unstable
    # orbits explicit. Log coordinates give exact power laws on unequal rings.
    squared = np.full_like(omega, np.nan)
    good = np.flatnonzero(speed > 0)
    split = np.diff(good) != 1
    if gaps is not None:
        split |= gaps[good[:-1]]
    for rows in np.split(good, np.flatnonzero(split) + 1):
        if len(rows) < 2:
            continue
        # Differentiate log angular momentum directly so a constant R v_c
        # has zero curvature even when two large logarithms nearly cancel.
        r, v = radius[rows], speed[rows]
        step = np.log1p(np.diff(r) / r[:-1])
        momentum = r * v
        change = np.diff(momentum)
        change[np.abs(change) <= 4 * np.finfo(float).eps * momentum[:-1]] = 0
        slopes = np.log1p(change / momentum[:-1]) / step
        gradient = np.empty_like(r)
        gradient[0], gradient[-1] = slopes[0], slopes[-1]
        gradient[1:-1] = (slopes[:-1] * step[1:] + slopes[1:] * step[:-1]) / (step[1:] + step[:-1])
        squared[rows] = 2 * omega[rows] ** 2 * gradient
    kappa = np.sqrt(squared, where=squared >= 0, out=np.full_like(squared, np.nan))
    return {
        "v_circ": SimArray(speed, _SPEED),
        "omega": SimArray(omega, _FREQUENCY),
        "kappa_squared": SimArray(squared, "km^2 s^-2 kpc^-2"),
        "kappa": SimArray(kappa, _FREQUENCY),
    }


def epicyclic_frequency(radius: Any, v_circ: Any) -> SimArray:
    """Epicyclic frequency of a measured or supplied circular velocity curve.

    Accept Bin1D result centers and a field such as bins["vcirc"], or independent
    vectors in physical kpc and km/s. Use a log-slope central difference at
    internal points and one-sided differences at the ends. Zero or missing
    speeds break the fit. Isolated points and negative kappa² give NaN.

    Parameters
    ----------
    radius : array-like
        Positive, finite and strictly increasing radii in kpc.
    v_circ : array-like
        Aligned nonnegative speeds in km/s. NaN marks missing samples.

    Returns
    -------
    SimArray
        Radial frequency in km/s/kpc, with the input shape.

    See Also
    --------
    RotationCurve : Supply the circular speed in a chosen mass model.
    ToomreQ : Combine the frequency with surface density and velocity support.

    Notes
    -----
    For near-circular orbits use kappa² = 2 (v_c/R)² d ln(R v_c)/d ln R.
    The derivative uses neighbouring log slopes weighted for unequal spacing.
    It is undefined across gaps and does not fit a smoothed rotation model.

    Examples
    --------
    >>> import numpy as np
    >>> from pynbodyext.properties import epicyclic_frequency
    >>> k = epicyclic_frequency([1, 2, 4], [10, 20, 40])
    >>> np.testing.assert_allclose(k, [20, 20, 20])
    """
    return _frequencies(_array(radius, "kpc"), _array(v_circ, _SPEED))["kappa"]


def _total(index: np.ndarray, values: np.ndarray, size: int) -> np.ndarray:
    return np.bincount(index, weights=values, minlength=size).astype(float, copy=False)


def _project(velocity: np.ndarray, axis: np.ndarray) -> np.ndarray:
    """Suppress only cancellation within the dot product's roundoff bound."""
    terms = velocity * axis
    projection = terms.sum(axis=1)
    bound = 4 * np.finfo(float).eps * np.abs(terms).sum(axis=1)
    projection[np.abs(projection) <= bound] = 0
    return projection
