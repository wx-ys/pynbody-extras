"""Annular geometry, orbital frequencies and planar velocity components."""

from typing import Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.util.arrays import array_unit_source, quantity_values, required_array

_SPEED = "km s^-1"
_FREQUENCY = "km s^-1 kpc^-1"


def _array(values: Any, unit: str, *, allow_gaps: bool = False) -> np.ndarray:
    source = array_unit_source(values) if allow_gaps else required_array(values, "Radii")
    raw = np.asarray(source)
    if raw.ndim != 1 or raw.dtype.kind not in "iuf":
        raise ValueError(f"Expected a vector of real values in {unit}.")
    if allow_gaps and np.ma.is_masked(values):
        # Never scale an invalid payload, even if it would overflow.
        valid = ~np.ma.getmaskarray(values)
        out = np.full(raw.shape, np.nan)
        out[valid] = quantity_values(source[valid], unit) if units.has_unit(source) else raw[valid]
        return out
    if units.has_unit(source):
        raw = quantity_values(source, unit)
    return raw.astype(float, copy=False)


def midplane_directions(nphi: int) -> np.ndarray:
    """Unit radial vectors in increasing azimuth, keeping cardinal directions exact."""
    index = np.arange(nphi)
    angle = (2 * np.pi / nphi) * index
    basis = np.column_stack((np.cos(angle), np.sin(angle), np.zeros(nphi)))
    cardinal = (4 * index) % nphi == 0
    basis[cardinal] = np.rint(basis[cardinal]) + 0.0
    return basis


def hits_midplane_sample(xyz: np.ndarray, radius: np.ndarray, basis: np.ndarray) -> bool:
    """Find unsoftened coincidences without forming all source–sample differences."""
    nphi = len(basis)
    if nphi == 4:
        on_axis = (xyz[:, 2] == 0) & ((xyz[:, 0] == 0) | (xyz[:, 1] == 0))
        return bool(np.isin(np.abs(xyz[on_axis, :2]).sum(axis=1), radius).any())
    xy = xyz[xyz[:, 2] == 0, :2]
    if not len(xy) or not len(radius):
        return False
    # Test the nearest azimuth and the two bracketing radii. Allow rounding
    # in trigonometric representations of the same non-cardinal direction.
    angle = np.arctan2(xy[:, 1], xy[:, 0])
    directions = basis[np.rint(angle * (nphi / (2 * np.pi))).astype(np.intp) % nphi, :2]
    right = np.searchsorted(radius, np.hypot(xy[:, 0], xy[:, 1]))
    for index in (right, right - 1):
        r = radius[index.clip(0, len(radius) - 1)]
        d = xy - directions * r[:, None]
        if np.any(np.hypot(d[:, 0], d[:, 1]) <= 8 * np.finfo(float).eps * r):
            return True
    return False


def circular_frequencies(radius: np.ndarray, speed: np.ndarray, gaps: np.ndarray | None = None) -> dict[str, SimArray]:
    """Return circular and epicyclic rates on connected radial segments, in physical units."""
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
        Aligned nonnegative speeds in km/s. NaN and masked entries mark gaps.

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
    return circular_frequencies(_array(radius, "kpc"), _array(v_circ, _SPEED, allow_gaps=True))["kappa"]


def _total(index: np.ndarray, values: np.ndarray, size: int) -> np.ndarray:
    return np.bincount(index, weights=values, minlength=size).astype(float, copy=False)


def _project(velocity: np.ndarray, axis: np.ndarray) -> np.ndarray:
    """Suppress only cancellation within the dot product's roundoff bound."""
    terms = velocity * axis
    projection = terms.sum(axis=1)
    bound = 4 * np.finfo(float).eps * np.abs(terms).sum(axis=1)
    projection[np.abs(projection) <= bound] = 0
    return projection
