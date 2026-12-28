"""Total and specific angular momenta in one particle frame."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import ArrayLike  # noqa: TC002 - public spin_angle_deg annotation
from pynbody.array import SimArray

from pynbodyext.kernels.vectors import _direction, angles

from ._radial import _radial_groups
from ._shared import grouped

if TYPE_CHECKING:
    from pynbody.snapshot import SimSnap

    from pynbodyext.calculate.bins._particle_inputs import ParticleInputs


def moments(sim: SimSnap, bins: ParticleInputs, reference: ArrayLike) -> dict[str, Any]:
    """Reuse complete-view spin only for the same normalized directed reference."""
    return grouped(sim, bins, measure, tuple(map(float, _direction(reference))))


def measure(
    sim: SimSnap, bins: ParticleInputs | None, reference: ArrayLike, component: ArrayLike | None = None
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
