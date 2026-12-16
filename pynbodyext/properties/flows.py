"""Instantaneous flow measurements in the current particle frame."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from pynbody.array import SimArray

from pynbodyext.calculate import Param, PropertyBase

if TYPE_CHECKING:
    from pynbody.snapshot import SimSnap

    from pynbodyext.filters.filt import ValueLike

__all__ = ["RadialMassFlux"]


@PropertyBase.dataclass
class RadialMassFlux(PropertyBase[SimArray]):
    """Measure the instantaneous signed mass flow through a spherical shell.

    Parameters
    ----------
    rmin, rmax : float, unit-like or calculator
        Inner (inclusive) and outer (exclusive) radii. Numbers use position
        units. Particles exactly at the origin have no radial direction.
    direction : {"net", "inflow", "outflow"}, default "net"
        Inflow is negative, outflow positive. Net flow sums both contributions.
    vmin : float, unit-like or calculator, default 0
        Minimum absolute radial velocity, inclusive. Numbers use velocity units.
    mass_field : str, default "mass"
        Nonnegative scalar mass per particle, e.g. a metal mass in place of total mass.

    Returns
    -------
    pynbody.array.SimArray
        Scalar rate in Msol/yr, zero when no particles contribute.

    Notes
    -----
    The estimator is sum(m * v_radial) / (rmax - rmin), as in Nelson et al.
    (2019, https://arxiv.org/abs/1902.05554). Positions and velocities are
    relative to the current origin and rest frame. Apply centering, periodic
    wrapping and any Hubble flow correction explicitly before measurement.
    The current view must supply finite positions, velocities and masses
    with units that allow conversion to a physical rate.

    Examples
    --------
    >>> from pynbodyext.filters import FamilyFilter
    >>> flow = RadialMassFlux("9 kpc", "11 kpc", direction="outflow", vmin="50 km s^-1")
    >>> rate = flow.filter(FamilyFilter("gas")).run(sim).value  # doctest: +SKIP
    """

    signature_name = "pynbodyext.properties.RadialMassFlux"

    rmin: Param[ValueLike] = Param(field_name="pos")
    rmax: Param[ValueLike] = Param(field_name="pos")
    direction: Literal["net", "inflow", "outflow"] = "net"
    vmin: Param[ValueLike] = Param(default=0.0, field_name="vel")
    mass_field: str = "mass"

    def __post_init__(self) -> None:
        if self.direction not in ("net", "inflow", "outflow"):
            raise ValueError("direction must be 'net', 'inflow' or 'outflow'.")

    def calculate(self, sim: SimSnap, params: Any = None) -> SimArray:
        rmin, rmax, vmin = float(params.rmin), float(params.rmax), float(params.vmin)
        if not 0 <= rmin < rmax < np.inf:
            raise ValueError("Shell bounds must be finite and satisfy 0 <= rmin < rmax.")
        if not 0 <= vmin < np.inf:
            raise ValueError("vmin must be finite and nonnegative.")

        pos, vel, mass = sim["pos"], sim["vel"], sim[params.mass_field]
        if mass.shape != (len(sim),):
            raise ValueError("mass_field must contain one mass per particle.")
        xyz, velocity, weights = np.asarray(pos), np.asarray(vel), np.asarray(mass)
        if not all(np.isfinite(field).all() for field in (xyz, velocity, weights)):
            raise ValueError("Positions, velocities and masses must be finite.")
        if np.any(weights < 0):
            raise ValueError("mass_field must contain nonnegative masses.")

        # Gather scalar dot products instead of copying two N x 3 arrays.
        # Exclude the origin before division, where a radial direction is undefined.
        radius = np.sqrt(np.einsum("ij,ij->i", xyz, xyz, dtype=float))
        shell = (radius > 0) & (radius >= rmin) & (radius < rmax)
        vr = np.einsum("ij,ij->i", xyz, velocity, dtype=float)[shell] / radius[shell]
        if params.direction == "inflow":
            keep = vr <= -vmin
        elif params.direction == "outflow":
            keep = vr >= vmin
        else:
            keep = np.abs(vr) >= vmin

        rate = np.sum(weights[shell] * vr, where=keep) / (rmax - rmin)
        units = mass.units * vel.units / pos.units
        return SimArray(rate, units, sim=sim.ancestor).in_units("Msol yr^-1")
