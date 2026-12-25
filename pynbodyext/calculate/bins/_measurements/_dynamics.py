"""Numerical kernels for circular speeds, velocity moments and disc stability."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.calculate.bins.statistics import Dispersion, Mean
from pynbodyext.util import deps
from pynbodyext.util._module_aliases import legacy_names as _legacy_names
from pynbodyext.util._particle_fields import _physical, _ratio, _real_scalar, gas_scalar

from ._radial import _enclosed, _radial_groups

if TYPE_CHECKING:
    from pynbody.snapshot import SimSnap

    from pynbodyext.calculate.bins.result import BinNDResult

_G = units.G.in_units("kpc km^2 s^-2 Msol^-1")
_SPEED = "km s^-1"
_FREQUENCY = "km s^-1 kpc^-1"


def validate_annuli(lo: np.ndarray, hi: np.ndarray) -> None:
    """Apply identical radial checks to live geometry and detached profiles."""
    if lo.ndim != 1 or lo.shape != hi.shape or not np.isfinite([lo, hi]).all() or np.any(lo < 0) or np.any(hi <= lo):
        raise ValueError("Require finite nonnegative radii and positive widths.")
    if np.any(lo[1:] < hi[:-1]):
        raise ValueError("Radial bins must be ordered and must not overlap.")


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
    validate_annuli(lo, hi)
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


def _total(index: np.ndarray, values: np.ndarray, size: int) -> np.ndarray:
    return np.bincount(index, weights=values, minlength=size).astype(float, copy=False)


def _project(velocity: np.ndarray, axis: np.ndarray) -> np.ndarray:
    """Suppress only cancellation within the dot product's roundoff bound."""
    terms = velocity * axis
    projection = terms.sum(axis=1)
    bound = 4 * np.finfo(float).eps * np.abs(terms).sum(axis=1)
    projection[np.abs(projection) <= bound] = 0
    return projection


def _moments(group: np.ndarray, mass: np.ndarray, values: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
    """Reduce only positive masses, while retaining all particles in the counts."""
    positive = mass > 0
    args = (values[positive], group[positive], mass[positive], size)
    return Mean("mean").vectorized_call(*args), Dispersion("disp").vectorized_call(*args)


def softening_kpc(method: str, softening: Any) -> float:
    """Normalize one physical softening length for the selected gravity model."""
    if method not in ("spherical", "midplane"):
        raise ValueError("method must be spherical or midplane.")
    if isinstance(softening, str) or units.is_unit(softening):
        softening = units.Unit(softening).ratio("kpc")
    elif isinstance(softening, SimArray) and softening.ndim == 0 and units.has_unit(softening):
        softening = (float(softening) * softening.units).ratio("kpc", **softening.conversion_context())
    if not _real_scalar(softening) or not 0 <= softening < np.inf:
        raise ValueError("softening must be a finite nonnegative length.")
    if method == "spherical" and softening:
        raise ValueError("Only the midplane model uses softening.")
    return float(softening)


def rotation_curve(sim: SimSnap, bins: BinNDResult, method: str, softening: float) -> dict[str, Any]:
    """Evaluate the selected mass distribution at the original radial centres."""
    softening = softening_kpc(method, softening)
    result = _geometry(sim, bins)
    _curve(sim, bins, result, method, softening)
    return result


def tracer_moments(
    sim: SimSnap, bins: BinNDResult, family: str, sound_speed_field: str, *, diagnostics: bool = True
) -> dict[str, Any]:
    """Surface density includes axial mass, while in-plane directions require R > 0."""
    result: dict[str, Any] = {}
    tracer = bins.star if family == "star" else bins.gas
    pop = tracer.sim
    group = tracer.model.particle_bin
    if group is None:
        raise ValueError("Disc stability requires tracer membership.")
    size = bins.nbins
    mass = gas_scalar(pop, "mass", "Msol")
    inside = group >= 0
    total = _total(group[inside], mass[inside], size)
    annulus_area: SimArray = bins.axes[0].annulus_area
    area = np.asarray(annulus_area.in_units("kpc^2", **sim.conversion_context()), dtype=float)
    density = total / area

    result.update(
        count=np.bincount(group[inside], minlength=size),
        mass=SimArray(total, "Msol"),
        surface_density=SimArray(density, "Msol kpc^-2"),
    )
    if family == "star" or diagnostics:
        xy = _physical(pop, "pos", "kpc")[:, :2]
        radii = np.linalg.norm(xy, axis=1)
        valid = inside & (radii > 0)
        index, weight = group[valid], mass[valid]
        motion_mass = _total(index, weight, size)
        direction = xy[valid] / radii[valid, None]
        vel = _physical(pop, "vel", _SPEED)[valid, :2] if len(pop) else np.empty((0, 2))
        radial = _project(vel, direction)
        azimuthal = _project(vel, direction[:, ::-1] * [-1, 1])
        mean, sigma = _moments(index, weight, radial, size)
        streaming = _ratio(_total(index, weight * azimuthal, size), motion_mass)

        result.update(
            kinematic_count=np.bincount(index, minlength=size),
            v_r=SimArray(mean, _SPEED),
            sigma_r=SimArray(sigma, _SPEED),
            v_phi=SimArray(streaming, _SPEED),
        )
        if not diagnostics:
            result["positive_count"] = np.bincount(index[weight > 0], minlength=size)
    if family == "gas":
        sound = gas_scalar(pop, sound_speed_field, _SPEED) if len(pop) else np.empty(0)
        support = np.sqrt(_ratio(_total(group[inside], mass[inside] * sound[inside] ** 2, size), total))
        result["sound_speed"] = SimArray(support, _SPEED)

    return result


def stability(tracer: dict[str, Any], family: str, kappa: np.ndarray) -> SimArray:
    """Classical razor-thin single-component Q."""
    support, coefficient = ("sigma_r", 3.36) if family == "star" else ("sound_speed", np.pi)
    density = np.asarray(tracer["surface_density"])
    return SimArray(_ratio(np.asarray(tracer[support]) * np.asarray(kappa), coefficient * _G * density), "1")


def velocity_anisotropy(sim: SimSnap, bins: BinNDResult) -> dict[str, Any]:
    """Spherical velocity moments in shells after subtracting each mean stream."""
    result = _geometry(sim, bins, "r")
    xyz = _physical(sim, "pos", "kpc")
    radius = np.linalg.norm(xyz, axis=1)
    group = bins.model.particle_bin
    if group is None:
        raise ValueError("Velocity moments require particle membership.")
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
        mean, sigma = _moments(index, weights, velocity, bins.nbins)
        result["v_" + component] = SimArray(mean, _SPEED)
        result["sigma_" + component] = SimArray(sigma, _SPEED)
        dispersions[component] = sigma
    tangential = dispersions["theta"] ** 2 + dispersions["phi"] ** 2
    result["beta"] = SimArray(1 - _ratio(tangential, 2 * dispersions["r"] ** 2), "1")
    return result


_legacy_names(__name__)
