"""Instantaneous canonical coordinates of bound tracers in a frozen reference field."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
from pynbody.array import SimArray

from pynbodyext.analysis.frequencies import meridional_resonance
from pynbodyext.analysis.orbital_frame import cylindrical, symmetry, tracers
from pynbodyext.analysis.orbits import PreparedOrbitField
from pynbodyext.analysis.potential import PotentialModel, _CompiledPotential
from pynbodyext.calculate.store.measurements import Measurement
from pynbodyext.kernels import circularity as circ, spherical_actions as sphere
from pynbodyext.kernels.axisymmetric_actions import MeridionalField, crosses_axis, cylindrical_motion, prolate_motion
from pynbodyext.kernels.confocal_actions import Components
from pynbodyext.kernels.field_diagnostics import inside_sample
from pynbodyext.kernels.orbit_units import ENERGY, FREQUENCY, MOMENTUM, Field
from pynbodyext.util._integers import as_integer
from pynbodyext.util.arrays import scalar_in_units

__all__ = ["ActionAngles", "orbital_actions"]

_REASONS = (
    "valid",
    "outside_field",
    "unbound",
    "weak_spin",
    "singular_chart",
    "no_positive_focus",
    "no_turning_point",
    "quadrature_failure",
    "poor_separation",
    "transition",
)
_METHODS = ("auto", "isochrone", "spherical", "cylindrical", "staeckel", "adiabatic")


class ActionAngles(Measurement):
    """Specific actions, canonical phases and angular frequencies with per-row diagnostics.

    Attributes
    ----------
    actions, angles, frequencies : SimArray
        (N, 3) in radial, azimuthal, vertical order. Units are kpc km/s,
        radians modulo 2 pi and km/s/kpc. The middle frequency is signed.
    valid, reason, converged : ndarray
        Accepted action estimates, codes into reasons, and independent
        numerical convergence. Signed Jphi remains measurable on rejected rows.
    angle_valid, frequency_valid : ndarray
        Separate (N, 3) masks. A zero oscillation has no measured phase.
    radial_bounds : SimArray
        (N, 2) turning points in kpc in the named radial_coordinate.
    vertical_limit : SimArray
        Maximum absolute prolate latitude in radians or cylindrical height
        in kpc. Not used in the spherical orbital plane.
    harmonic_limit : ndarray
        (N, 2) flags for the limiting radial and vertical Jacobians at
        stable double roots or unresolved radial separations.
    action_error, angle_error, frequency_error : SimArray
        Absolute order-doubling differences, in the units of each measurement.
    separation_error, barrier, resonance_residual : ndarray
        Mixed-potential defect, normalized focal-axis barrier and nearest
        low-order radial/vertical frequency relation. Unavailable values are NaN.
    meridional_family : ndarray
        Index into meridional_families. Only exact, nonsingular oblate
        solutions with Jphi exactly zero receive a box or loop label.
    potential_quality, in_sample_bounds, turning_in_sample_bounds : optional
        Adaptive field decision, point coverage and conservative coverage
        of the estimated excursion. For explicit projection only the original
        source_potential_quality and source_in_sample_bounds apply.
    ids : ndarray or None
        Stellar IDs in measurement order, when provided.

    See Also
    --------
    orbital_actions : Measure actions, angles and frequencies at a phase point.
    OrbitActionFit : Fit a stationary orbit over many observed phases.

    Notes
    -----
    A small quadrature discrepancy cannot certify a separable field.
    Check approximate, low_momentum, near_transition and near_resonance
    separately. A small frequency residual alone cannot identify trapping.

    Examples
    --------
    >>> from pynbodyext.properties import orbital_actions, isochrone_potential
    >>> a = orbital_actions(isochrone_potential(1e11, 2), [6, 0, 1], [12, 140, 5])
    >>> assert a.jphi[0] == 840
    """

    if TYPE_CHECKING:
        actions: SimArray
        angles: SimArray
        frequencies: SimArray
        valid: np.ndarray
        reason: np.ndarray
        converged: np.ndarray
        near_transition: np.ndarray
        near_resonance: np.ndarray
        barrier: np.ndarray
        meridional_family: np.ndarray
        separation_error: np.ndarray
        action_error: SimArray

    @property
    def jr(self) -> SimArray:
        """Radial action in kpc km/s."""
        return self["actions"][:, 0]

    @property
    def jphi(self) -> SimArray:
        """Signed specific angular momentum about the selected pole."""
        return self["actions"][:, 1]

    @property
    def jz(self) -> SimArray:
        """Vertical action, equal to L minus absolute Lz in a spherical field."""
        return self["actions"][:, 2]


@dataclass(frozen=True)
class _Plan:
    method: str
    exact: bool
    field: Field
    limits: tuple[float, float, float]
    focus: float | None
    mu: float
    scale: float
    components: Components = ()
    quality: dict[str, Any] | None = None
    reference: PotentialModel | None = None


def action_options(
    method: str, focal_length: Any, order: int, rtol: float, gamma: float, max_defect: float, symmetrize: bool
) -> tuple[float | None, int, float, float, float]:
    """Normalize integration controls for direct measurements and recipe construction."""
    if method not in _METHODS or not isinstance(symmetrize, bool):
        raise ValueError(f"Choose a method from {_METHODS} and a Boolean symmetrize.")
    n = as_integer(order, "order", 8)
    tolerance = scalar_in_units(rtol, None, "rtol")
    coupling = scalar_in_units(gamma, None, "gamma")
    defect = scalar_in_units(max_defect, None, "max_defect")
    focal = None if focal_length is None else scalar_in_units(focal_length, "kpc", "focal_length")
    if n % 2 or n > 512 or not 0 < tolerance < 1 or defect < 0:
        raise ValueError("Use even order in [8,512], rtol in (0,1) and nonnegative max_defect.")
    if coupling < 0 or (method != "adiabatic" and coupling != 0):
        raise ValueError("A nonnegative gamma correction applies only to the adiabatic method.")
    if focal is not None and (method not in ("auto", "staeckel") or focal <= 0):
        raise ValueError("Use positive focal_length with the Stäckel method.")
    return focal, n, tolerance, coupling, defect


def _common_focus(parts: tuple[dict[str, Any], ...]) -> float | None:
    """Compare squared foci at the precision of the original squared lengths."""
    # Use the best-conditioned component. Computing a²-b² for a nearly
    # spherical component loses relative precision in the focal length.
    scales = sorted((c["scale_radius"], c["vertical_scale"]) for c in parts)
    a, b = scales[0]
    d2 = (a - b) * (a + b)
    for r, z in scales[1:]:
        candidate = (r - z) * (r + z)
        if (candidate == 0) != (d2 == 0) or abs(candidate - d2) > 8 * np.finfo(float).eps * (r * r + z * z):
            return None
    return float(np.sqrt(d2))


def _plan(model: Any, method: str, focal: float | None, frame: np.ndarray, average: bool) -> _Plan:
    if callable(model):
        if method in ("auto", "isochrone") or average:
            raise ValueError("An external field requires an explicit symmetry method without symmetrize.")
        if getattr(model, "batch_dependent", False) is True:
            raise ValueError(
                "Action quadrature requires a field independent of the query batch. "
                "For particle_field with FMM use block_size=1 or theta=0."
            )
        source = None
        limits = (np.inf, -np.inf, np.inf)
        if isinstance(model, _CompiledPotential):
            source = model.source_model()
            aligned = symmetry(source, frame[2])
            if aligned not in ("spherical", "axisymmetric"):
                raise ValueError(f"Field is {aligned}. Supply a symmetric reference.")
            if method == "spherical" and aligned != "spherical":
                raise ValueError("Spherical quadrature requires a spherical field.")
            limits = circ.domain(source.components)
        prepared = PreparedOrbitField(model)
        return _Plan(
            method,
            method in ("spherical", "cylindrical"),
            prepared.evaluate,
            limits,
            focal,
            0,
            0,
            quality=prepared.potential_quality,
            reference=source,
        )
    if not isinstance(model, PotentialModel):
        raise TypeError("Supply a frozen potential model, stellar features or a force callable.")
    if average:
        model = model.axisymmetric(frame[2])
    aligned = symmetry(model, np.array([0.0, 0.0, 1.0]) if average else frame[2])
    if aligned not in ("spherical", "axisymmetric"):
        raise ValueError(f"Field is {aligned}. Supply a symmetric reference or request symmetrize=True.")
    parts = model.components
    iso = all(c["kind"] == "isochrone" for c in parts)
    scales = {c["scale_radius"] for c in parts} if iso else set()
    known = _common_focus(parts) if iso else None
    analytic = aligned == "spherical" and len(scales) == 1
    if method == "auto":
        method = "staeckel" if focal is not None or aligned != "spherical" else "isochrone" if analytic else "spherical"
    if method == "isochrone" and not analytic:
        raise ValueError("Analytic isochrone actions require one spherical isochrone scale.")
    if method == "spherical" and aligned != "spherical":
        raise ValueError("Spherical quadrature requires a spherical field.")
    if method == "staeckel" and focal is None and known:
        focal = known
    exact = method in ("isochrone", "spherical") or bool(
        method == "staeckel"
        and known is not None
        and focal is not None
        and np.isclose(focal, known, rtol=32 * np.finfo(float).eps, atol=0)
    )
    prepared = PreparedOrbitField(model)
    return _Plan(
        method,
        exact,
        prepared.evaluate,
        circ.domain(parts),
        focal,
        model.gravity * sum(c["mass"] for c in parts),
        next(iter(scales)) if analytic else 0.0,
        tuple((model.gravity * part["mass"], part["scale_radius"], part["vertical_scale"]) for part in parts)
        if exact and method == "staeckel"
        else (),
        prepared.potential_quality,
        reference=model,
    )


def validate_toy(model: PotentialModel) -> None:
    """Require exact canonical toy coordinates before any Fourier fit."""
    if not isinstance(model, PotentialModel) or not _plan(model, "auto", None, np.eye(3), False).exact:
        raise ValueError("Use a spherical or exactly separable oblate toy model.")


def _check_external(field: Field, p: np.ndarray, spherical: bool) -> None:
    """Catch incompatible external symmetries at probe points before reducing to two coordinates."""
    radius = np.linalg.norm(p[:12], axis=1)
    radius = radius[radius > 0]
    if not len(radius):
        return
    q = np.outer(radius, [0.8, 0, 0.6])
    phi, force = field(q)
    angle = np.pi / np.sqrt(5)
    c, s = np.cos(angle), np.sin(angle)
    matrices = [np.diag([1, 1, -1]), np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])]
    if spherical:
        matrices.append(np.eye(3)[[2, 1, 0]])
    for matrix in matrices:
        test, acc = field(q @ matrix.T)
        if not np.allclose(phi, test, rtol=1e-9, atol=1e-11) or not np.allclose(
            force @ matrix.T, acc, rtol=1e-9, atol=1e-10
        ):
            raise ValueError("The external field fails the requested symmetry check.")


def _empty(n: int) -> sphere.Coordinates:
    return sphere.Coordinates(*(np.full((n, 3), np.nan) for _ in range(3)))


class _Solution(NamedTuple):
    """One quadrature block in the chosen coordinate chart."""

    fine: sphere.Coordinates
    coarse: sphere.Coordinates
    bounds: np.ndarray
    height: np.ndarray
    harmonic: np.ndarray
    defect: np.ndarray
    barrier: np.ndarray


def _solve(
    plan: _Plan,
    p: np.ndarray,
    v: np.ndarray,
    j: np.ndarray,
    phi: np.ndarray,
    energy: np.ndarray,
    order: int,
    gamma: float,
    focus: np.ndarray,
) -> _Solution:
    zero = np.zeros(len(p))
    harmonic = np.zeros((len(p), 2), bool)
    if plan.method == "isochrone":
        point, bounds = sphere.analytic(p, v, j, energy, plan.mu, plan.scale)
        return _Solution(point, point, bounds, zero + np.nan, harmonic, zero, zero + np.nan)
    if plan.method == "spherical":
        fine, coarse, radial = sphere.numerical(plan.field, p, v, j, phi, order)
        harmonic[:, 0] = radial.harmonic
        bounds = np.column_stack((radial.lo, radial.hi))
        return _Solution(fine, coarse, bounds, zero + np.nan, harmonic, zero, zero + np.nan)
    R, vR, lz = cylindrical(p, v)
    field = MeridionalField(plan.field, plan.limits[0], min(-plan.limits[1], plan.limits[2]))
    args = field, R, p[:, 2], vR, v[:, 2], lz, phi
    if plan.method == "staeckel":
        sep = prolate_motion(*args, focus, order, components=plan.components)
    else:
        sep = cylindrical_motion(*args, order, gamma)
    azimuth = np.arctan2(p[:, 1], p[:, 0])
    fine = sep.canonical(azimuth, lz, fine=True)
    coarse = sep.canonical(azimuth, lz, fine=False)
    bounds = np.column_stack((sep.radial.lo, sep.radial.hi))
    harmonic = np.column_stack((sep.radial.harmonic, sep.vertical.harmonic))
    return _Solution(fine, coarse, bounds, sep.vertical.hi, harmonic, sep.defect, sep.barrier)


def _selection(
    plan: _Plan, p: np.ndarray, v: np.ndarray, j: np.ndarray, weak: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]:
    """Check field support, coordinate singularities, escape and focal length per row."""
    n = len(p)
    reason = np.zeros(n, dtype=np.int8)
    radius, vr, lz = cylindrical(p, v)
    covered = circ.covered(p, plan.limits)
    distance = np.linalg.norm(p, axis=1)
    polar = plan.method in ("isochrone", "spherical")
    singular = distance == 0 if polar else (radius == 0) | (np.abs(lz) <= 1e-13 * radius * np.linalg.norm(v, axis=1))
    if plan.exact and plan.method == "staeckel":
        singular &= (lz != 0) | (radius == 0)
    if plan.exact and plan.method == "cylindrical":
        crossing = covered & (radius > 0) & (lz == 0)
        if crossing.any():
            singular[crossing] = ~crosses_axis(plan.field, radius[crossing], vr[crossing])
    if plan.reference is not None and circ.point_mass(plan.reference.components):
        singular |= (j == 0).all(axis=1)
    reason[singular] = 4
    reason[~covered] = 1
    phi = np.full(n, np.nan)
    measured = covered & (distance > 0)
    if measured.any():
        phi[measured] = plan.field(p[measured])[0]
    energy = phi + np.sum(v * v, axis=1) * 0.5
    if plan.reference is not None:
        reason[energy >= 0] = 2
    if weak:
        reason[:] = 3
        lz[:] = np.nan
    focus = np.full(n, np.nan)
    if plan.method == "staeckel":
        rows = reason == 0
        if plan.focus is None:
            field = MeridionalField(plan.field, plan.limits[0], min(-plan.limits[1], plan.limits[2]))
            focus[rows] = field.focal(radius[rows], p[rows, 2])
        else:
            focus[rows] = plan.focus
        reason[rows & ~np.isfinite(focus)] = 5

    return reason, phi, energy, lz, focus, polar


def _turning_coverage(
    method: str,
    pole: np.ndarray,
    q: np.ndarray,
    u: np.ndarray,
    bounds: np.ndarray,
    height: np.ndarray,
    focus: np.ndarray,
    envelope: tuple[float, float, float, float, float],
) -> np.ndarray:
    """Enclose the estimated orbit in the original fit's radial and vertical limits."""
    lo, hi, max_r, zmin, zmax = envelope
    inner, outer = bounds.T
    radius = outer
    if method in ("spherical", "isochrone"):
        # The measured pole can differ from the native z of a spherical fit.
        # In the radial limit bound the excursion on the line through q.
        j = np.cross(q, u)
        length = circ.angular_lengths(j, q, u, rtol=8 * np.finfo(float).eps)
        r = np.linalg.norm(q, axis=1)
        sine = np.divide(np.abs(q[:, 2]), r, out=np.zeros_like(r), where=r > 0)
        np.divide(np.hypot(j[:, 0], j[:, 1]), length, out=sine, where=length > 0)
        z = outer * sine
    elif method == "staeckel":
        # With x = Delta sinh(u) and latitude b, r² = x² + Delta² sin²(b).
        sine = np.sin(height)
        radius = np.hypot(outer, focus * sine)
        z = np.hypot(outer, focus) * sine
    else:
        radius = np.hypot(outer, height)
        z = height
    if method not in ("spherical", "isochrone"):
        # Bound projections of a tilted cylinder in the fit's original chart.
        # The spherical envelope is invariant under this rotation.
        tilt = np.hypot(*pole[:2])
        z, outer = np.minimum(radius, abs(pole[2]) * z + tilt * outer), np.minimum(radius, outer + tilt * z)
    return (inner >= lo) & (radius <= hi) & (outer <= max_r) & (z <= min(-zmin, zmax))


def _coordinate_support(
    values: sphere.Coordinates,
    valid: np.ndarray,
    frequency_error: np.ndarray,
    angle_error: np.ndarray,
    lz: np.ndarray,
    method: str,
    rtol: float,
) -> None:
    """Mask phases and derivatives independently of converged action areas."""
    actions, angles, freq = values
    actions[~valid] = np.nan
    actions[:, 1] = lz
    tol = max(1e-7, 10 * rtol)
    freq_ok = valid[:, None] & (frequency_error <= tol * np.abs(freq))
    if method == "adiabatic":
        freq_ok[:] = False
        angle_error[:] = frequency_error[:] = np.nan
    freq_ok[:, ::2] &= freq[:, ::2] > 0
    freq_ok[:, 1] &= freq[:, 1] * lz > 0
    freq[~freq_ok] = np.nan
    angles[angles >= 2 * np.pi] = 0.0
    angles[~(freq_ok & (angle_error <= tol))] = np.nan


def orbital_actions(
    source: Any,
    position: Any = None,
    velocity: Any = None,
    *,
    method: str = "auto",
    axis: Any = None,
    symmetrize: bool = False,
    focal_length: Any = None,
    order: int = 64,
    rtol: float = 1e-6,
    gamma: float = 0.0,
    max_defect: float = 0.1,
) -> ActionAngles:
    """Measure actions and canonical phases in a stationary symmetric reference field.

    Parameters
    ----------
    source : PotentialModel, StellarFeatures or callable
        Frozen potential, identified targets and their fitted field, or a
        vectorized field in the aligned frame as for integrate_orbit.
    position, velocity : array-like, optional
        Centred (N, 3) or (3,) phase points in kpc and km/s. A snapshot
        supplies both. Omit for a StellarFeatures source.
    method : {"auto", "isochrone", "spherical", "staeckel", "cylindrical", "adiabatic"}
        Auto selects the analytic isochrone, spherical quadrature or prolate
        separation. The last can be approximate. Specify the symmetry for a
        callable. Cylindrical separation requires Phi(R,z) = U(R) + V(z).
    axis : array-like, optional
        Directed normal, by default the stellar pole or positive z.
    symmetrize : bool, default False
        Explicitly use an even azimuthal average of the supplied mass model.
    focal_length : length, optional
        Positive prolate focal length in kpc. Otherwise use an exact known
        length or estimate a positive length from the local force gradients.
    order : int, default 64
        Even quadrature order in [8, 512]. Also evaluate at half order.
    rtol : float, default 1e-6
        Relative action convergence target, with a floor for a cold component.
    gamma : float, default 0
        Nonnegative adiabatic correction to the midplane angular momentum
        magnitude in units of the vertical action. Only actions are returned
        for that approximation.
    max_defect : float, default 0.1
        Maximum local potential cross difference on a three by three
        turning grid. Normalize each of nine rectangles separately.

    Returns
    -------
    ActionAngles
        Detached results including signed Lz, distinct phase and frequency
        masks and the per-row reasons for a missing estimate.

    See Also
    --------
    guiding_centre : Identify circular orbits with the measured angular momentum.
    integrate_orbit : Test estimates along the same trajectory.

    Notes
    -----
    The phase reference places pericentre on the ascending node. In
    coupled coordinates an arbitrary plane crossing need not have zero
    canonical vertical phase. The spherical polar action is L minus absolute Lz.
    In prolate coordinates the radial bounds refer to focal length times
    sinh(u). At exactly zero Lz an exact oblate model permits the
    reflected radial (box) or latitude (loop) limit away from the
    separatrix. The azimuthal phase and derivative remain undefined.
    A finite grid limits both turning points and separation checks.
    External fields must obey the declared symmetry throughout the orbit
    and return the same value when other quadrature nodes change. A callable
    marked batch_dependent=True is rejected. For a prepared FMM field use
    block_size=1 or theta=0, then check symmetry and spatial accuracy.
    They need no specified potential zero and are tested for bounded motion
    by the turning points. Numerical convergence cannot rule out trapping.

    References
    ----------
    Binney (2012), MNRAS 426, 1324, sections 2 and 2.1.
    Sanders & Binney (2016), MNRAS 457, 2107.
    Wright & Binney (2026), doi:10.1093/mnras/stag839.

    Examples
    --------
    >>> from pynbodyext.properties import isochrone_potential, orbital_actions
    >>> model = isochrone_potential(1e11, 3, vertical_scale=1)
    >>> a = orbital_actions(model, [8, 0, 0], [30, -120, 15])
    >>> assert a.valid[0] and a.jphi[0] < 0
    """
    focal, order, rtol, gamma, max_defect = action_options(
        method, focal_length, order, rtol, gamma, max_defect, symmetrize
    )
    model, q, u, frame, ids, weak = tracers(source, position, velocity, axis)
    p, v = q @ frame.T, u @ frame.T
    plan = _plan(model, method, focal, frame, symmetrize)
    if plan.reference is None:
        _check_external(plan.field, p, plan.method == "spherical")
    n = len(p)
    # Rotating a radial line can leave a spurious orbital pole at the
    # scale of cross-product rounding. Preserve the measured signed Lz
    # column, but use the reflected radial limit for spherical motion.
    j = np.cross(p, v)
    j[circ.angular_lengths(j, p, v, rtol=8 * np.finfo(float).eps) == 0] = 0
    reason, phi, energy, lz, focus, polar = _selection(plan, p, v, j, weak)
    bounds = np.full((n, 2), np.nan)
    height = np.full(n, np.nan)
    harmonic = np.zeros((n, 2), bool)
    defect, barrier = np.full(n, np.nan), np.full(n, np.nan)
    values, coarse = _empty(n), _empty(n)
    rows = np.flatnonzero(reason == 0)
    for start in range(0, len(rows), 1024):
        i = rows[start : start + 1024]
        fine, rough, bounds[i], height[i], harmonic[i], defect[i], barrier[i] = _solve(
            plan, p[i], v[i], j[i], phi[i], energy[i], order, gamma, focus[i]
        )
        for dst, src in zip((*values, *coarse), (*fine, *rough), strict=True):
            dst[i] = src
    actions, angles, freq = values
    difference = np.abs(actions - coarse.actions)
    frequency_error = np.abs(freq - coarse.frequencies)
    angle_error = np.abs((angles - coarse.angles + np.pi) % (2 * np.pi) - np.pi)
    scale = np.abs(actions).sum(axis=1)
    low = np.abs(lz) <= 0.1 * scale
    zero_plane = (lz == 0) & (plan.method == "staeckel") & plan.exact
    transition = (low | zero_plane) & (np.abs(barrier) < 0.05)
    reason[zero_plane & (np.abs(barrier) < 1e-9) & (reason == 0)] = 9
    converged = np.all(difference <= rtol * (np.abs(actions) + 1e-8 * scale[:, None]), axis=1)
    turning = np.isfinite(bounds).all(axis=1) & (polar | np.isfinite(height))
    reason[(reason == 0) & ~turning] = 6
    reason[(reason == 0) & ~converged] = 7
    if not polar:
        limit = 1e-7 if plan.method == "cylindrical" else max_defect
        reason[(reason == 0) & ~(defect <= limit)] = 8
        if not plan.exact:
            reason[(reason == 0) & transition] = 9
    valid = reason == 0
    _coordinate_support(values, valid, frequency_error, angle_error, lz, plan.method, rtol)
    relation, residual = meridional_resonance(freq)
    ecc = np.divide(
        bounds[:, 1] - bounds[:, 0], bounds.sum(axis=1), out=np.full(n, np.nan), where=bounds.sum(axis=1) > 0
    )
    coordinate = "r" if polar else "delta_sinh_u" if plan.method == "staeckel" else "R"
    quality: dict[str, Any] = {}
    if plan.quality is not None:
        envelope = plan.quality["sample_bounds_kpc"]
        quality.update(
            potential_quality=plan.quality,
            in_sample_bounds=inside_sample(q, envelope),
            turning_in_sample_bounds=valid
            & _turning_coverage(plan.method, frame[2], q, u, bounds, height, focus, envelope),
        )
    elif symmetrize:
        quality = {"source_" + key: value for key, value in model.quality_summary(q).items()}
    return ActionAngles(
        **quality,
        ids=ids,
        method=plan.method,
        axis=frame[2] if not weak else np.full(3, np.nan),
        symmetrized=symmetrize,
        approximate=not plan.exact,
        order=order if plan.method != "isochrone" else 0,
        rtol=rtol,
        gamma=gamma,
        focal_length=SimArray(focus, "kpc"),
        max_defect=max_defect,
        energy=SimArray(energy, ENERGY),
        actions=SimArray(actions, MOMENTUM),
        angles=SimArray(angles, "rad"),
        frequencies=SimArray(freq, FREQUENCY),
        action_error=SimArray(difference, MOMENTUM),
        angle_error=SimArray(angle_error, "rad"),
        frequency_error=SimArray(frequency_error, FREQUENCY),
        radial_bounds=SimArray(bounds, "kpc"),
        vertical_limit=SimArray(height, "rad" if plan.method == "staeckel" else "kpc"),
        harmonic_limit=harmonic,
        radial_coordinate=coordinate,
        eccentricity=ecc,
        separation_error=defect,
        barrier=barrier,
        meridional_family=np.where(zero_plane & valid, np.where(barrier > 0, 1, 2), 0).astype(np.int8),
        meridional_families=("unclassified", "box", "loop"),
        relation=relation,
        resonance_residual=residual,
        near_resonance=residual <= 0.01,
        low_momentum=low,
        near_transition=transition,
        retrograde=lz < 0,
        converged=converged,
        reason=reason,
        reasons=_REASONS,
        valid=valid,
        angle_valid=np.isfinite(angles),
        frequency_valid=np.isfinite(freq),
        columns=("radial", "azimuthal", "vertical"),
    )
