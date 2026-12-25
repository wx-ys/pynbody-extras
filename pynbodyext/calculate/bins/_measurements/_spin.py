"""Total and specific angular momenta in one particle frame."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import ArrayLike  # noqa: TC002 - public spin_angle_deg annotation
from pynbody.array import SimArray

from pynbodyext.util._module_aliases import legacy_names as _legacy_names

from ._radial import _radial_groups

if TYPE_CHECKING:
    from pynbody.snapshot import SimSnap

    from pynbodyext.calculate.bins.result import BinNDResult


def _direction(value: ArrayLike) -> np.ndarray:
    vector = np.asarray(value)
    if vector.shape != (3,) or vector.dtype.kind not in "iuf":
        raise ValueError("Expected a real three-component vector.")
    vector = np.asarray(vector, dtype=float)
    scale = np.max(np.abs(vector))
    if not np.isfinite(scale) or scale == 0:
        raise ValueError("A spin direction requires a finite, nonzero vector.")
    return vector / scale


def _angles(vectors: np.ndarray, reference: np.ndarray) -> np.ndarray:
    # A common scale drops out of atan2. Bound both factors before taking
    # cross and dot products so even very large angular momenta are safe.
    scaled = vectors / np.max(np.abs(vectors), axis=-1, keepdims=True)
    sine = np.hypot.reduce(np.cross(scaled, reference), axis=-1)
    cosine = np.einsum("...i,i->...", scaled, reference)
    return np.degrees(np.arctan2(sine, cosine))


def spin_angle_deg(first: ArrayLike, second: ArrayLike) -> float:
    """Return the angle in degrees between two directed spin vectors.

    Both inputs must be finite, nonzero real vectors of shape (3,) in the
    same coordinate frame. Magnitudes and units may differ. Opposite spins
    give 180 degrees and invalid directions raise ValueError.

    Parameters
    ----------
    first, second : array-like
        Directed angular momenta of two selections, each with three components.

    Returns
    -------
    float
        Unsigned angular separation in [0, 180] degrees.

    Raises
    ------
    ValueError
        A vector is nonfinite, zero or has the wrong shape.

    See Also
    --------
    AngMomVec : Measure the angular momentum of each component.
    SpinProfile : Retain radius-dependent misalignments.

    Notes
    -----
    For unit directions u and v compute atan2(|u × v|, u · v) in degrees.
    Retain the sign of the dot product to distinguish counter-rotation.
    Subtract a common centre and bulk velocity before measuring the spins.

    Examples
    --------
    >>> from pynbodyext.properties import spin_angle_deg
    >>> spin_angle_deg([0, 0, 2], [0, 0, -1])
    180.0
    """
    return float(_angles(_direction(first), _direction(second)))


def angles(momentum: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Directed angles in degrees, leaving cancelled and empty shells undefined."""
    result = np.full(len(momentum), np.nan)
    oriented = np.any(momentum != 0, axis=1)
    result[oriented] = _angles(momentum[oriented], reference)
    return result


def measure(
    sim: SimSnap, bins: BinNDResult | None, reference: ArrayLike, component: ArrayLike | None = None
) -> dict[str, Any]:
    """Measure integrated or binned spin with the reference in the same frame."""
    reference = _direction(reference)
    selected = np.ones(len(sim), dtype=bool) if component is None else np.asarray(component)
    if selected.dtype.kind != "b" or selected.shape != (len(sim),):
        raise ValueError("component must supply one boolean per particle in the current view.")

    if bins is None:
        size = 1
        group = np.zeros(np.count_nonzero(selected), dtype=np.intp)
    else:
        group = _radial_groups(sim, bins)[selected]
        size = bins.nbins

    mass, pos, vel = sim["mass"], sim["pos"], sim["vel"]
    weights = np.asarray(mass, dtype=float)[selected]
    xyz = np.asarray(pos, dtype=float)[selected]
    velocity = np.asarray(vel, dtype=float)[selected]
    if not all(np.isfinite(field).all() for field in (weights, xyz, velocity)):
        raise ValueError("Masses, positions and velocities must be finite.")
    if np.any(weights < 0):
        raise ValueError("Masses must be nonnegative.")

    context = sim.conversion_context()
    weights *= mass.units.ratio("Msol", **context)
    if bins is not None:
        inside = group >= 0
        group, weights, xyz, velocity = group[inside], weights[inside], xyz[inside], velocity[inside]
    orbital = np.cross(xyz, velocity)
    retrograde = np.einsum("ij,j->i", orbital, reference) < 0
    count = np.bincount(group, minlength=size)
    total = np.bincount(group, weights=weights, minlength=size)
    backwards = np.bincount(group, weights=weights * retrograde, minlength=size)
    momentum = np.column_stack(
        [np.bincount(group, weights=weights * axis, minlength=size) for axis in orbital.T]
    ).astype(float, copy=False)
    momentum *= pos.units.ratio("kpc", **context) * vel.units.ratio("km s^-1", **context)
    if not np.isfinite(momentum).all() or not np.isfinite(total).all():
        raise ValueError("Total mass and angular momentum must be finite.")

    specific = np.full_like(momentum, np.nan)
    fraction = np.full(size, np.nan)
    np.divide(momentum, total[:, None], out=specific, where=total[:, None] > 0)
    np.divide(backwards, total, out=fraction, where=total > 0)
    angle = angles(momentum, reference)

    row = 0 if bins is None else slice(None)
    result = {
        "count": count[row],
        "mass": SimArray(total[row], "Msol"),
        "angular_momentum": SimArray(momentum[row], "Msol kpc km s^-1"),
        "specific_angular_momentum": SimArray(specific[row], "kpc km s^-1"),
        "angle_deg": angle[row],
        "retrograde_fraction": fraction[row],
    }
    if bins is not None:
        lower: SimArray = bins.mins
        upper: SimArray = bins.maxs
        result["r_min"] = lower.in_units("kpc", **context)
        result["r_max"] = upper.in_units("kpc", **context)
    return result


_legacy_names(__name__)
