"""Invert the stable circular sequence without conflating angular momentum and energy."""

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.analysis.orbital_frame import cylindrical, symmetry, tracers
from pynbodyext.analysis.potential import PotentialModel
from pynbodyext.analysis.stellar import StellarFeatures
from pynbodyext.calculate.store.measurements import Measurement
from pynbodyext.kernels import circularity as circ
from pynbodyext.kernels.dynamics import circular_frequencies
from pynbodyext.kernels.orbit_units import ENERGY, FREQUENCY, MOMENTUM, SPEED, physical
from pynbodyext.util._integers import as_integer
from pynbodyext.util.arrays import increasing_edges, scalar_in_units

__all__ = ["GuidingOrbits", "guiding_centre"]

_REASONS = (
    "valid",
    "outside_field",
    "unbound",
    "weak_spin",
    "outside_curve",
    "ambiguous_orbit",
    "unstable",
    "low_momentum",
    "asymmetric_field",
)


class GuidingOrbits(Measurement):
    """Guiding circles and independent circularity diagnostics, one row per tracer.

    Attributes
    ----------
    radius, guiding_radius, offset, epicycle_amplitude : SimArray
        Cylindrical R, Rg, R minus Rg and local harmonic amplitude in kpc.
    omega, kappa : SimArray
        Signed circular and radial epicyclic frequencies at Rg in km/s/kpc.
    epicycle_fraction : ndarray
        Estimated harmonic amplitude divided by guiding radius.
    lz, jc : SimArray
        Signed angular momentum and positive equal-energy circular momentum in kpc km/s.
    epsilon, epsilon_local : ndarray
        Lz / Jc(E) and Lz / (R vc). Missing denominators yield NaN.
    momentum_floor : SimArray
        Effective lower limit on absolute specific angular momentum for each
        guiding inversion, in kpc km/s. Includes resolution at force reversals.
    valid, reason, hits : ndarray
        Guiding solution mask, index into reasons and number of intersected branches.
    circularity_valid, local_valid, energy_hits : ndarray
        Availability of each normalization and branch count in the energy inversion.
    potential_quality, in_sample_bounds : dict, ndarray, optional
        Adaptive force decision and input coverage. guiding_in_sample_bounds,
        circle_in_sample_bounds and local_circle_in_sample_bounds test the
        complete guiding, equal-energy and local rings independently.
    ids : ndarray or None
        Stable integers when measured from stellar features.

    See Also
    --------
    guiding_centre : Measure these quantities from tracers or a rotation curve.
    StellarFeatures : Inspect the adopted stellar frame and circularities.

    Notes
    -----
    A finite local speed ratio does not certify a bound orbit. The curve alone
    gives no escape test. Check energy_known and the reference symmetry.

    Examples
    --------
    >>> from pynbodyext.properties import guiding_centre
    >>> g = guiding_centre(dict(radius=[1, 3], v_circ=[2, 2]), [2, 0, 0], [0, -2, 0])
    >>> assert g.valid[0] and g.lz[0] < 0
    """

    if TYPE_CHECKING:
        radius: SimArray
        guiding_radius: SimArray
        lz: SimArray
        valid: np.ndarray
        reason: np.ndarray
        epsilon: np.ndarray
        epsilon_local: np.ndarray
        offset: SimArray


def _measured_curve(source: Mapping[str, Any]) -> dict[str, np.ndarray]:
    r = physical(source["radius"], "kpc", "radius")
    if np.ma.is_masked(source["v_circ"]):
        raise ValueError("Use NaN for a missing circular speed.")
    speed = source["v_circ"]
    raw = np.asarray(speed)
    if raw.dtype.kind not in "iuf":
        raise ValueError("Circular speeds must be real.")
    scale = float(speed.units.ratio(SPEED)) if units.has_unit(speed) else 1.0
    vc = raw.astype(float) * scale
    if r.ndim != 1 or len(r) < 2 or vc.shape != r.shape:
        raise ValueError("Require at least two aligned radius and v_circ samples.")
    curve = {"radius": r, "vc": vc, "jc": r * vc}
    if "r_min" in source or "r_max" in source:
        if "r_min" not in source or "r_max" not in source:
            raise ValueError("Specify both radial bin bounds.")
        lo, hi = (physical(source[k], "kpc", k) for k in ("r_min", "r_max"))
        if lo.shape != r.shape or hi.shape != r.shape or np.any((lo >= r) | (hi <= r)) or np.any(lo[1:] < hi[:-1]):
            raise ValueError("Invalid radial bin bounds.")
        curve["gaps"] = lo[1:] != hi[:-1]
    return curve


def _sample(
    model: PotentialModel, p: np.ndarray, v: np.ndarray, pole: np.ndarray, radii: Any, nphi: int
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    limits = circ.domain(model.components)
    field_ok = circ.covered(p, limits, singular_origin=circ.point_mass(model.components))
    if radii is None:
        r = circ.radial_grid(np.linalg.norm(p[field_ok], axis=1), limits, pole)
    else:
        r = increasing_edges(physical(radii, "kpc", "radii"), "radii")
        if len(r) < 2 or r[0] <= 0:
            raise ValueError("Use at least two positive circular radii.")
    evaluate = model.compile()
    curve = circ.sample_curve(evaluate, pole, r, nphi, limits)
    energy = np.full(len(p), np.nan)
    if field_ok.any():
        energy[field_ok] = np.asarray(evaluate(p[field_ok])[0]) + 0.5 * np.sum(v[field_ok] ** 2, axis=1)
    return curve, energy, field_ok


def _status(
    hits: np.ndarray,
    freq: np.ndarray,
    radius: np.ndarray,
    vr: np.ndarray,
    lz: np.ndarray,
    floor: np.ndarray,
    reference: str,
    allow_average: bool,
    weak: bool,
    energy: np.ndarray,
    field_ok: np.ndarray,
    rg: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool, np.ndarray]:
    """Keep energy support independent of angular-momentum support on each row."""
    reason = np.zeros(len(lz), dtype=np.int8)
    reason[hits == 0] = 4
    reason[(hits == 1) & ~(freq > 0)] = 6
    reason[hits > 1] = 5
    low = np.abs(lz) <= floor
    reason[low] = 7
    asymmetric = reference not in ("spherical", "axisymmetric", "measured_curve")
    if asymmetric and not allow_average:
        reason[:] = 8
    if weak:
        reason[:] = 3
        radius[:] = vr[:] = lz[:] = floor[:] = np.nan
        low[:] = False
        hits[:] = 0
    reason[energy >= 0] = 2
    reason[~field_ok] = 1
    valid = reason == 0
    rg[~valid] = freq[~valid] = np.nan
    usable = field_ok & (energy < 0) & (not weak) & (not asymmetric or allow_average)
    return reason, valid, low, asymmetric, usable


def guiding_centre(
    source: Any,
    position: Any = None,
    velocity: Any = None,
    *,
    axis: Any = None,
    radii: Any = None,
    nphi: int = 64,
    min_lz: Any = 0.0,
    allow_average: bool = False,
) -> GuidingOrbits:
    """Find a unique stable guiding circle for each signed angular momentum.

    Parameters
    ----------
    source : PotentialModel, StellarFeatures or mapping
        Centred model, identified stellar targets with their own field, or a
        measured rotation curve with radius and v_circ in the chosen plane.
    position, velocity : array-like, optional
        Physical (N, 3) or (3,) in kpc and km/s. A snapshot can supply both.
        Omit for stellar features.
    axis : array-like, optional
        Directed pole. Defaults to the measured stellar axis or positive z.
    radii : array-like, optional
        Increasing positive kpc knots for a model. Default spans tracer scales.
        Sample extra rings next to resolved sign changes of the mean radial force.
    nphi : int, default 64
        Ring quadrature size. Resolve more than twice the retained angular order.
        One azimuth suffices for a strictly symmetric, exactly aligned field.
    min_lz : angular momentum, default 0
        Exclude absolute specific momenta at or below this value in kpc km/s.
        Relative roundoff and unresolved branches at force reversals can raise
        the threshold. See momentum_floor.
    allow_average : bool, default False
        Permit reference circles in an asymmetric field's azimuthal average.

    Returns
    -------
    GuidingOrbits
        One row per tracer, with positive guiding radii for either sense of rotation.

    See Also
    --------
    RotationCurve : Measure a speed curve on an existing radial grid.
    StellarKinematics : Select stars and compute equal-energy circularities.

    Notes
    -----
    Solve Rg vc(Rg) = |Lz| without extrapolation across gaps or extrema.
    In a full field separately solve Ec(Rc) = E. The instantaneous offset
    and harmonic amplitude sqrt(offset² + (vR/kappa)²) are distinct. Use
    the amplitude only near a circular orbit. An accepted asymmetry retains
    the actual tracer energy and uses averaged circular quantities.

    Examples
    --------
    >>> from pynbodyext.properties import guiding_centre, isochrone_potential
    >>> g = guiding_centre(isochrone_potential(1e11, 2), [8, 0, 0], [0, -120, 0])
    >>> assert g.valid[0] and g.epsilon[0] < 0
    """
    nphi = as_integer(nphi, "nphi", 4)
    floor = scalar_in_units(min_lz, MOMENTUM, "min_lz")
    if floor < 0 or not isinstance(allow_average, bool):
        raise ValueError("Use nonnegative min_lz and Boolean allow_average.")
    model, p, v, frame, ids, weak = tracers(source, position, velocity, axis)
    radius, vr, lz = cylindrical(p @ frame.T, v @ frame.T)
    n = len(p)
    known = isinstance(model, PotentialModel)
    quality = model.quality_summary(p) if known else {}
    if known:
        reference = symmetry(model, frame[2])
        if nphi <= 2 * circ.angular_order(model.components):
            raise ValueError("Increase nphi to resolve the retained angular modes.")
        if (
            isinstance(source, StellarFeatures)
            and axis is None
            and radii is None
            and not weak
            and nphi == source["nphi"]
        ):
            curve = {k: np.asarray(a) for k, a in source["curve"].items()}
            energy = np.asarray(source["energy"].in_units(ENERGY))
            field_ok = np.isfinite(energy)
        else:
            # Do not apply the symmetry classification's tilt tolerance here.
            # One sample integrates only an exactly constant ring.
            aligned = not frame[2, :2].any() and reference in ("spherical", "axisymmetric")
            curve, energy, field_ok = _sample(model, p, v, frame[2], radii, 1 if aligned else nphi)
    elif isinstance(model, Mapping) and {"radius", "v_circ"} <= model.keys():
        if radii is not None:
            raise ValueError("Use the measured curve's own radii.")
        reference = "measured_curve"
        curve = _measured_curve(model)
        energy = np.full(n, np.nan)
        field_ok = np.ones(n, bool)
    else:
        raise TypeError("Supply a potential, stellar features or a measured rotation curve.")
    kappa = np.asarray(circular_frequencies(curve["radius"], curve["vc"], curve.get("gaps"))["kappa"])
    rg, hits, local, freq = circ.guiding_orbits(curve, lz, radius, kappa)
    jc, rc = np.full(n, np.nan), np.full(n, np.nan)
    energy_hits = np.zeros(n, dtype=int)
    if known:
        jc, rc, energy_hits = circ.circular_energy(curve, energy)
        floor = max(floor, circ.edge_floor(curve, frame[2], circ.domain(model.components)))
    threshold = np.maximum(floor, 1e-12 * radius * np.linalg.norm(v, axis=1))
    reason, valid, low, asymmetric, usable = _status(
        hits, freq, radius, vr, lz, threshold, reference, allow_average, weak, energy, field_ok, rg
    )
    jc[~usable] = rc[~usable] = np.nan
    if asymmetric and not allow_average:
        local[:] = np.nan
    local[~field_ok] = np.nan
    offset = radius - rg
    amplitude = np.hypot(offset, vr / freq)
    local_valid = np.isfinite(local) & np.isfinite(lz)
    if quality:
        bounds = quality["potential_quality"]["sample_bounds_kpc"]
        quality.update(
            guiding_in_sample_bounds=circ.sampled_circles(rg, frame[2], bounds),
            circle_in_sample_bounds=circ.sampled_circles(rc, frame[2], bounds),
            local_circle_in_sample_bounds=local_valid & circ.sampled_circles(radius, frame[2], bounds),
        )
    return GuidingOrbits(
        **quality,
        ids=ids,
        axis=np.full(3, np.nan) if weak else frame[2],
        reference=reference,
        averaged=asymmetric and allow_average,
        energy_known=known,
        energy=SimArray(energy.copy(), ENERGY),
        radius=SimArray(radius, "kpc"),
        radial_speed=SimArray(vr, SPEED),
        lz=SimArray(lz, MOMENTUM),
        jc=SimArray(jc, MOMENTUM),
        circular_radius=SimArray(rc, "kpc"),
        epsilon=lz / jc,
        epsilon_local=lz / local,
        guiding_radius=SimArray(rg, "kpc"),
        kappa=SimArray(freq, FREQUENCY),
        offset=SimArray(offset, "kpc"),
        epicycle_amplitude=SimArray(amplitude, "kpc"),
        epicycle_fraction=amplitude / rg,
        omega=SimArray(lz / rg**2, FREQUENCY),
        energy_hits=energy_hits,
        circularity_valid=np.isfinite(jc),
        local_valid=local_valid,
        valid=valid,
        reason=reason,
        reasons=_REASONS,
        hits=hits,
        retrograde=lz < 0,
        low_momentum=low,
        momentum_floor=SimArray(threshold, MOMENTUM),
    )
