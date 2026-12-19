"""Component angular momentum and orientation in a shared particle frame."""

from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from pynbody import units
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap

from pynbodyext.calculate import BinNDResult, CalculatorBase, Param, PropertyBase

__all__ = ["SpinProfile", "spin_angle_deg"]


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
    """
    return float(_angles(_direction(first), _direction(second)))


def _radial_groups(sim: SimSnap, bins: BinNDResult) -> np.ndarray:
    """Return the existing radial assignment after checking its frame and units."""
    if not isinstance(bins, BinNDResult) or bins.ndim != 1 or bins.axes[0].prop not in ("r", "rxy"):
        raise ValueError("bins must be a single radial axis over r or rxy.")
    groups = bins.model.particle_bin
    if bins.sim is not sim or groups is None:
        raise ValueError("bins must use the same particle view. Select the target with component.")
    # Explicit edges are interpreted numerically by the radial axis.
    # The original spec still carries any units the caller supplied.
    spec = bins.model.calculator.axes_specs[0]
    radial_units = getattr(bins.mins, "units", None)
    if radial_units is None:
        raise ValueError("Radial bins must have length units.")
    for name in ("edges", "lows", "highs"):
        bounds = getattr(spec, name)
        if units.has_units(bounds) and bounds.units != radial_units:
            raise ValueError(f"Explicit {name} must use the radial field's current units ({radial_units}).")
    return groups


@PropertyBase.dataclass
class SpinProfile(PropertyBase[dict[str, Any]]):
    """Measure one component's angular momentum relative to a reference.

    Parameters
    ----------
    reference : array-like or calculator
        A finite, nonzero three-vector in the active frame. A calculator
        such as AngMomVec can measure a different component.
    component : boolean mask or filter, optional
        Select the target particles in the shared input. The reference
        and radial bins see the full input before this mask is applied.
    bins : Bin1D, optional
        Use an unfiltered radial axis ("r" or "rxy") in the same frame.
        Supply edges, lows and highs in the radial field's current units.
        For other units use bounds such as vmin="0 pc", vmax="1500 pc"
        with nbins. Omit bins for one integrated measurement.

    Returns
    -------
    dict
        Particle count, mass in Msol, angular_momentum in Msol kpc km/s,
        specific_angular_momentum in kpc km/s, angle_deg and
        retrograde_fraction. Profiles add r_min and r_max in kpc and have
        one row per shell. Vectors have a final axis of length three.

    Notes
    -----
    The total spin is the sum of m (r cross v). The specific spin is this
    vector divided by the total mass. Only negative projected spins count
    as retrograde, and the denominator includes all selected mass. At zero
    mass both the fraction and specific spin are NaN. A zero total spin
    has no angle, even if the retrograde fraction is well defined.
    Apply centering, wrapping and velocity shifts to this calculator or
    its enclosing Pipeline so all components share one frame.

    Examples
    --------
    >>> from pynbodyext.calculate import Bin1D
    >>> from pynbodyext.filters import FamilyFilter
    >>> from pynbodyext.properties import AngMomVec
    >>> stars = AngMomVec().filter(FamilyFilter("star"))
    >>> shells = Bin1D("r", edges=[0, 2, 5], include_rightmost=False)
    >>> profile = SpinProfile(stars, component=FamilyFilter("gas"), bins=shells)
    >>> profile(sim)["angle_deg"]  # doctest: +SKIP
    """

    signature_name = "pynbodyext.properties.SpinProfile"

    reference: Param[ArrayLike]
    component: Param[ArrayLike | None] = Param(default=None, kw_only=True)
    bins: Param[BinNDResult | None] = Param(default=None, kw_only=True)

    def __post_init__(self) -> None:
        for name in ("reference", "component", "bins"):
            node = getattr(self, name)
            if isinstance(node, CalculatorBase) and node.scope.transforms:
                raise ValueError(f"Apply transforms to SpinProfile or its Pipeline instead of {name}.")

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, Any]:
        reference = _direction(params.reference)
        selected = np.ones(len(sim), dtype=bool) if params.component is None else np.asarray(params.component)
        if selected.dtype.kind != "b" or selected.shape != (len(sim),):
            raise ValueError("component must supply one boolean per particle in the current view.")

        bins = params.bins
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
        angle = np.full(size, np.nan)
        np.divide(momentum, total[:, None], out=specific, where=total[:, None] > 0)
        np.divide(backwards, total, out=fraction, where=total > 0)
        oriented = np.any(momentum != 0, axis=1)
        angle[oriented] = _angles(momentum[oriented], reference)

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
            result["r_min"] = bins.mins.in_units("kpc", **context)
            result["r_max"] = bins.maxs.in_units("kpc", **context)
        return result
