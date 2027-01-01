"""Instantaneous flow measurements in the current particle frame."""

from typing import Any, NamedTuple

import numpy as np
from pynbody import units
from pynbody.snapshot import SimSnap

from pynbodyext.kernels.radial import radial_projection
from pynbodyext.util._particle_fields import shell_radii


def _check_direction(direction: str) -> None:
    if direction not in ("net", "inflow", "outflow"):
        raise ValueError("direction must be 'net', 'inflow' or 'outflow'.")


class _Crossings(NamedTuple):
    rows: np.ndarray
    coordinates: np.ndarray
    normal_speed: np.ndarray
    uncertain: np.ndarray
    mass: np.ndarray
    velocity: np.ndarray
    rate_units: units.UnitBase
    velocity_units: units.UnitBase


def _crossings(
    sim: SimSnap, params: Any, rmin: float, rmax: float, *, planar: bool = False, hubble: float = 0.0
) -> _Crossings:
    vmin = float(params.vmin)
    if not 0 <= vmin < np.inf:
        raise ValueError("vmin must be finite and nonnegative.")

    pos, vel = sim["pos"], sim["vel"]
    mass = sim[params.mass_field] if isinstance(params.mass_field, str) else params.mass_field
    if mass.shape != (len(sim),):
        raise ValueError("mass_field must contain one mass per particle.")
    xyz, velocity, weights = np.asarray(pos), np.asarray(vel), np.asarray(mass)
    if not all(np.isfinite(field).all() for field in (xyz, velocity, weights)):
        raise ValueError("Positions, velocities and masses must be finite.")
    if np.any(weights < 0):
        raise ValueError("mass_field must contain nonnegative masses.")

    # The centre or midplane has no outward direction. Preserve row order
    # and multiplicity when gathering temperatures and metal abundances.
    if planar:
        coordinate = np.abs(xyz[:, 2].astype(float))
    else:
        # The field defines fixed membership. Normalize the velocity and
        # compute Hubble expansion with the unrounded geometric distance.
        norm = np.sqrt(np.einsum("ij,ij->i", xyz, xyz, dtype=float))
        coordinate = shell_radii(sim, norm=norm)
    rows = np.flatnonzero((coordinate > 0) & (coordinate >= rmin) & (coordinate < rmax))
    if planar:
        vr = np.sign(xyz[rows, 2]) * velocity[rows, 2].astype(float)
        uncertain = np.zeros(len(rows), dtype=bool)
    else:
        vr, uncertain = radial_projection(xyz[rows], velocity[rows], norm[rows], hubble)
    if params.direction == "inflow":
        keep = vr <= -vmin
    elif params.direction == "outflow":
        keep = vr >= vmin
    else:
        keep = np.abs(vr) >= vmin
    rows = rows[keep]
    return _Crossings(
        rows,
        coordinate[rows],
        vr[keep],
        uncertain[keep],
        weights[rows],
        velocity,
        mass.units * vel.units / pos.units,
        vel.units,
    )
