"""Circular and random motions in a common Bin1D reference frame."""

from collections.abc import Mapping
from typing import Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap

from pynbodyext.calculate import BinNDResult, CalcRuntime, CalculatorBase, Param, PropertyBase
from pynbodyext.util import deps

from ._gas import freeze_axis, gas_scalar
from .binding import _physical, _real_scalar
from .cgm import _ratio
from .equilibrium import _enclosed
from .ppv import _resolve_sequence
from .spin import _radial_groups

__all__ = ["RotationCurve", "ToomreQ", "VelocityAnisotropy", "epicyclic_frequency"]

_G = units.G.in_units("kpc km^2 s^-2 Msol^-1")
_SPEED = "km s^-1"
_FREQUENCY = "km s^-1 kpc^-1"


def _same_frame(bins: Any) -> None:
    if isinstance(bins, CalculatorBase) and bins.scope.transforms:
        raise ValueError("Apply transforms to the measurement or its Pipeline, not the input axis or curve.")


def _geometry(sim: SimSnap, bins: BinNDResult, prop: str | None = None) -> dict[str, Any]:
    """Use one radial membership and physical axis, even for comoving coordinates."""
    _radial_groups(sim, bins)
    axis = bins.axes[0]
    if prop is not None and axis.prop != prop:
        raise ValueError(f"Use a Bin1D axis over {prop}.")
    length = getattr(bins.mins, "units", None)
    if length is None or (axis.units is not None and units.Unit(axis.units) != length):
        raise ValueError("Bin units must match the radial field.")
    if not np.isfinite(np.asarray(sim[axis.prop])).all():
        raise ValueError("Radii must be finite.")
    scale = length.ratio("kpc", **sim.conversion_context())
    lo, hi = (np.asarray(x, dtype=float) * scale for x in (bins.mins, bins.maxs))
    if not np.isfinite(lo).all() or not np.isfinite(hi).all() or np.any(lo < 0) or np.any(hi <= lo):
        raise ValueError("Require finite nonnegative radii and positive widths.")
    if np.any(lo[1:] < hi[:-1]):
        raise ValueError("Overlapping annuli are not supported.")
    radius = np.asarray(bins.centers, dtype=float) * scale
    return {"r_min": SimArray(lo, "kpc"), "r_max": SimArray(hi, "kpc"), "radius": SimArray(radius, "kpc")}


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
    """
    return _frequencies(_array(radius, "kpc"), _array(v_circ, _SPEED))["kappa"]


def _midplane(sim: SimSnap, radius: np.ndarray, softening: float, mass: np.ndarray) -> np.ndarray:
    """Sample the inward radial force at radii in the snapshot's position units."""
    if not np.any(mass > 0):
        return np.zeros_like(radius)
    if not deps.GRAVITY_NATIVE_AVAILABLE:
        raise ImportError(
            "Midplane rotation requires the compiled gravity solver. " + deps.native_unavailable_reason(),
            name=deps.NATIVE_MODULE,
        ) from deps.native_import_error()
    from pynbodyext.gravity import KernelKind, calculate_acceleration

    if np.any(mass == 0):
        sim = sim[mass > 0]
    scale = sim["pos"].units.ratio("kpc", **sim.conversion_context())
    # Four exact cardinal directions avoid roundoff at the axes.
    basis = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    points = (radius[:, None, None] * basis).reshape(-1, 3)
    if not softening:
        xyz = np.asarray(sim["pos"])
        on_axis = (xyz[:, 2] == 0) & ((xyz[:, 0] == 0) | (xyz[:, 1] == 0))
        if np.isin(np.abs(xyz[on_axis, :2]).sum(axis=1), radius).any():
            raise ValueError("Positive softening is required for a mass at a midplane sample.")
    acceleration = calculate_acceleration(
        sim,
        positions=points,
        method="direct",
        softening=softening / scale if softening else None,
        kernel=KernelKind.Plummer if softening else KernelKind.No,
    )
    inward = -np.einsum("ijk,jk->ij", np.asarray(acceleration).reshape(-1, 4, 3), basis).mean(axis=1)
    squared = inward * (radius * scale) * units.kpc.in_units("km")
    return np.sqrt(squared, where=squared >= 0, out=np.full_like(squared, np.nan))


def _curve(sim: SimSnap, bins: BinNDResult, result: dict[str, Any], method: str, softening: float) -> None:
    radius = np.asarray(result["radius"])
    # Do not round-trip through physical units. Even a one-ulp shift can
    # turn a coincident gravity sample into a near-singular point force.
    position = sim["pos"]
    positions = np.asarray(position, dtype=float)
    if not np.isfinite(positions).all():
        raise ValueError("Particle positions must be finite.")
    native = np.asarray(bins.centers, dtype=float)
    length = getattr(bins.mins, "units", None)
    if length is not None and length != position.units:
        native = native * length.ratio(position.units, **sim.conversion_context())
    mass = gas_scalar(sim, "mass", "Msol")
    enclosed = _enclosed(np.linalg.norm(positions, axis=1), mass, native)
    result["enclosed_mass"] = SimArray(enclosed, "Msol")
    if method == "spherical":
        speed = np.sqrt(_G * enclosed / radius)
    else:
        speed = _midplane(sim, native, softening, mass)
    result.update(_frequencies(radius, speed, np.asarray(result["r_min"])[1:] != np.asarray(result["r_max"])[:-1]))


@PropertyBase.dataclass
class RotationCurve(PropertyBase[dict[str, Any]]):
    """Measure circular speed and epicyclic frequency at Bin1D centers.

    Use r or rxy in the desired frame. The spherical model includes all
    selected mass strictly inside each center in 3D, even below the first
    bin. The midplane model samples the signed inward radial force at four
    azimuths in the xy plane using direct gravity and optional Plummer
    softening (bare kpc). Outward forces have no circular speed. In both
    models kappa uses epicyclic_frequency and breaks at gaps in coverage.
    The source is the selected snapshot, without implicit parent particles.
    """

    signature_name = "pynbodyext.properties.RotationCurve"

    bins: Param[BinNDResult]
    method: str = Param.static(default="spherical", kw_only=True)
    softening: Param[Any] = Param(default=0.0, target_units="kpc", kw_only=True)

    def __post_init__(self) -> None:
        _same_frame(self.bins)
        if self.method not in ("spherical", "midplane"):
            raise ValueError("method must be spherical or midplane.")

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, Any]:
        if not _real_scalar(params.softening) or not 0 <= params.softening < np.inf:
            raise ValueError("softening must be a finite nonnegative length.")
        if params.method == "spherical" and params.softening:
            raise ValueError("Only the midplane model uses softening.")
        result = _geometry(sim, params.bins)
        _curve(sim, params.bins, result, params.method, params.softening)
        return result


def _total(index: np.ndarray, values: np.ndarray, size: int) -> np.ndarray:
    return np.bincount(index, weights=values, minlength=size).astype(float, copy=False)


def _project(velocity: np.ndarray, axis: np.ndarray) -> np.ndarray:
    """Suppress only cancellation within the dot product's roundoff bound."""
    terms = velocity * axis
    projection = terms.sum(axis=1)
    bound = 4 * np.finfo(float).eps * np.abs(terms).sum(axis=1)
    projection[np.abs(projection) <= bound] = 0
    return projection


def _moments(
    group: np.ndarray, mass: np.ndarray, values: np.ndarray, total: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Population mean and dispersion, centering before the second reduction."""
    # Center before even the first reduction. Constant streams then have
    # exactly zero dispersion, and beta remains undefined in those bins.
    offset = np.full(len(total), -np.inf)
    np.maximum.at(offset, group, values)
    centered = values - offset[group]
    mean = _ratio(_total(group, mass * centered, len(total)), total)
    variance = _ratio(_total(group, mass * (centered - mean[group]) ** 2, len(total)), total)
    return mean + offset, np.sqrt(variance)


def _use_curve(curve: Any, result: dict[str, Any]) -> None:
    if isinstance(curve, Mapping):
        for key in ("r_min", "r_max"):
            other = _array(curve[key], "kpc")
            if other.shape != result[key].shape or not np.allclose(other, np.asarray(result[key]), rtol=1e-12, atol=0):
                raise ValueError("Rotation curve and tracer bins must match physically.")
        curve = curve["v_circ"]
    speed = _array(curve, _SPEED)
    gaps = np.asarray(result["r_min"])[1:] != np.asarray(result["r_max"])[:-1]
    result.update(_frequencies(np.asarray(result["radius"]), speed, gaps))


@PropertyBase.dataclass
class ToomreQ(PropertyBase[dict[str, Any]]):
    """Thin one-component Toomre stability in annuli of a Bin1D("rxy").

    The default spherical gravity uses the whole supplied selection. Pass
    a RotationCurve calculator on matching bins to choose a separate mass
    distribution, or circular speeds at the ring centers in km/s.
    Select family="star" for sigma_R kappa/(3.36 G Sigma) or family="gas"
    for c_s kappa/(pi G Sigma). The latter uses a supplied sound speed
    field and its mass-weighted RMS. Use a centered, face-on frame.

    Surface density uses all tracer mass. On-axis particles have no radial
    direction and do not contribute to the stellar dispersion or v_phi.
    Empty or zero-mass bins and undefined frequencies have NaN Q.
    """

    signature_name = "pynbodyext.properties.ToomreQ"

    bins: Param[BinNDResult]
    family: str = Param.static(default="star", kw_only=True)
    rotation_curve: Param[Any] = Param(default=None, kw_only=True)
    sound_speed_field: str = Param.static(default="cs", kw_only=True)

    def __post_init__(self) -> None:
        _same_frame(self.bins)
        _same_frame(self.rotation_curve)
        freeze_axis(self, "rotation_curve")
        if self.family not in ("star", "gas"):
            raise ValueError("family must be star or gas.")
        if not isinstance(self.sound_speed_field, str) or not self.sound_speed_field.strip():
            raise ValueError("sound_speed_field must be a field name.")

    def resolve_params(self, runtime: CalcRuntime) -> dict[str, Any]:
        values = super().resolve_params(runtime)
        _resolve_sequence(runtime, values, "rotation_curve", _SPEED)
        return values

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, Any]:
        bins = params.bins
        result = _geometry(sim, bins, "rxy")
        if params.rotation_curve is None:
            _curve(sim, bins, result, "spherical", 0.0)
        else:
            _use_curve(params.rotation_curve, result)
        tracer = bins.star if params.family == "star" else bins.gas
        pop = tracer.sim
        group = tracer.model.particle_bin
        size = bins.nbins
        mass = gas_scalar(pop, "mass", "Msol")
        inside = group >= 0
        total = _total(group[inside], mass[inside], size)
        area = np.asarray(bins.axes[0].annulus_area.in_units("kpc^2", **sim.conversion_context()), dtype=float)
        density = total / area
        xy = _physical(pop, "pos", "kpc")[:, :2]
        radii = np.linalg.norm(xy, axis=1)
        valid = inside & (radii > 0)
        index, weight = group[valid], mass[valid]
        motion_mass = _total(index, weight, size)
        direction = xy[valid] / radii[valid, None]
        vel = _physical(pop, "vel", _SPEED)[valid, :2] if len(pop) else np.empty((0, 2))
        radial = _project(vel, direction)
        azimuthal = _project(vel, direction[:, ::-1] * [-1, 1])
        mean, sigma = _moments(index, weight, radial, motion_mass)
        streaming = _ratio(_total(index, weight * azimuthal, size), motion_mass)
        result.update(
            count=np.bincount(group[inside], minlength=size),
            mass=SimArray(total, "Msol"),
            surface_density=SimArray(density, "Msol kpc^-2"),
            kinematic_count=np.bincount(index, minlength=size),
            v_r=SimArray(mean, _SPEED),
            sigma_r=SimArray(sigma, _SPEED),
            v_phi=SimArray(streaming, _SPEED),
        )
        support, coefficient = sigma, 3.36
        if params.family == "gas":
            sound = gas_scalar(pop, params.sound_speed_field, _SPEED) if len(pop) else np.empty(0)
            support = np.sqrt(_ratio(_total(group[inside], mass[inside] * sound[inside] ** 2, size), total))
            result["sound_speed"] = SimArray(support, _SPEED)
            coefficient = np.pi
        result["Q"] = SimArray(_ratio(support * np.asarray(result["kappa"]), coefficient * _G * density), "1")
        return result


@PropertyBase.dataclass
class VelocityAnisotropy(PropertyBase[dict[str, Any]]):
    """Mass-weighted beta = 1 - (sigma_theta² + sigma_phi²)/(2 sigma_r²).

    Use Bin1D("r"). Subtract the shell mean of each spherical velocity
    component, including streaming rotation. The local polar basis uses
    azimuth zero on the z-axis. Exclude particles at the origin. Undefined
    moments and bins without radial dispersion have NaN beta.
    """

    signature_name = "pynbodyext.properties.VelocityAnisotropy"

    bins: Param[BinNDResult]

    def __post_init__(self) -> None:
        _same_frame(self.bins)

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, Any]:
        bins = params.bins
        result = _geometry(sim, bins, "r")
        xyz = _physical(sim, "pos", "kpc")
        radius = np.linalg.norm(xyz, axis=1)
        group = bins.model.particle_bin
        inside = (group >= 0) & (radius > 0)
        index = group[inside]
        weights = gas_scalar(sim, "mass", "Msol")[inside]
        total = _total(index, weights, bins.nbins)
        result.update(count=np.bincount(index, minlength=bins.nbins), mass=SimArray(total, "Msol"))
        velocities = _physical(sim, "vel", _SPEED)[inside]
        radial = xyz[inside] / radius[inside, None]
        rho = np.hypot(radial[:, 0], radial[:, 1])
        phi = np.zeros_like(radial)
        phi[:, 1] = 1
        phi[rho > 0, :2] = radial[rho > 0, 1::-1] * [-1, 1] / rho[rho > 0, None]
        dispersions = {}
        for component, axis in (("r", radial), ("theta", np.cross(phi, radial)), ("phi", phi)):
            velocity = _project(velocities, axis)
            mean, sigma = _moments(index, weights, velocity, total)
            result["v_" + component] = SimArray(mean, _SPEED)
            result["sigma_" + component] = SimArray(sigma, _SPEED)
            dispersions[component] = sigma
        tangential = dispersions["theta"] ** 2 + dispersions["phi"] ** 2
        result["beta"] = SimArray(1 - _ratio(tangential, 2 * dispersions["r"] ** 2), "1")
        return result
