"""Numerical kernels for circular speeds, velocity moments and disc stability."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.kernels.dynamics import _SPEED, _project, _total, circular_frequencies
from pynbodyext.kernels.gravity_options import check_order
from pynbodyext.kernels.moments import grouped_dispersion, grouped_mean
from pynbodyext.kernels.radial import _enclosed
from pynbodyext.util import deps
from pynbodyext.util._integers import as_integer
from pynbodyext.util._particle_fields import _physical, _ratio, _real_scalar, gas_scalar

from ._radial import _geometry
from ._shared import grouped

if TYPE_CHECKING:
    from pynbody.snapshot import SimSnap

    from pynbodyext.calculate.bins._particle_inputs import ParticleInputs

_G = units.G.in_units("kpc km^2 s^-2 Msol^-1")


def _midplane(
    sim: SimSnap, radius: np.ndarray, softening: float, mass: np.ndarray, options: tuple[str, float, int, int]
) -> np.ndarray:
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
    solver, theta, order, threads = options
    acceleration = calculate_acceleration(
        sim,
        positions=points,
        method=solver,
        theta=theta,
        multipole_order=order,
        threads=threads,
        softening=softening / scale if softening else None,
        kernel=KernelKind.Plummer if softening else KernelKind.No,
    )
    inward = -np.einsum("ijk,jk->ij", np.asarray(acceleration).reshape(-1, 4, 3), basis).mean(axis=1)
    squared = inward * (radius * scale) * units.kpc.in_units("km")
    return np.sqrt(squared, where=squared >= 0, out=np.full_like(squared, np.nan))


def _curve(
    sim: SimSnap,
    bins: ParticleInputs,
    result: dict[str, Any],
    method: str,
    softening: float,
    options: tuple[str, float, int, int],
) -> None:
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
        speed = _midplane(sim, native, softening, mass, options)
    result.update(
        circular_frequencies(radius, speed, np.asarray(result["r_min"])[1:] != np.asarray(result["r_max"])[:-1])
    )


def _moments(group: np.ndarray, mass: np.ndarray, values: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
    """Reduce only positive masses, while retaining all particles in the counts."""
    positive = mass > 0
    args = (values[positive], group[positive], mass[positive], size)
    return grouped_mean(*args), grouped_dispersion(*args)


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


def rotation_settings(
    method: str, solver: str, theta: float, multipole_order: int, threads: int
) -> tuple[str, float, int, int]:
    """Normalize the numerical choices used by both radial query surfaces."""
    if method not in ("spherical", "midplane"):
        raise ValueError("method must be spherical or midplane.")
    check_order(solver, multipole_order, isolated=True)
    if not _real_scalar(theta) or not 0 <= theta < np.inf:
        raise ValueError("theta must be finite and nonnegative.")
    options = solver, float(theta), int(multipole_order), as_integer(threads, "threads", 0)
    if method == "spherical" and options != ("direct", 0.5, 3, 0):
        raise ValueError("Only the midplane model takes particle solver settings.")
    return options


def circular(
    sim: SimSnap,
    bins: ParticleInputs,
    method: str,
    softening: Any,
    solver: str = "direct",
    theta: float = 0.5,
    multipole_order: int = 3,
    threads: int = 0,
) -> dict[str, Any]:
    """Share a curve only for equivalent physical and numerical settings."""
    options = rotation_settings(method, solver, theta, multipole_order, threads)
    return grouped(sim, bins, rotation_curve, method, softening_kpc(method, softening), options)


def rotation_curve(
    sim: SimSnap, bins: ParticleInputs, method: str, softening: float, options: tuple[str, float, int, int]
) -> dict[str, Any]:
    """Evaluate the selected mass distribution at the original radial centres."""
    result = _geometry(sim, bins)
    _curve(sim, bins, result, method, softening, options)
    return result


def tracer(
    sim: SimSnap, bins: ParticleInputs, family: str, sound_speed_field: str, *, diagnostics: bool
) -> dict[str, Any]:
    """Stellar moments always use velocities. Gas diagnostics require additional inputs."""
    sound = sound_speed_field if family == "gas" else "cs"
    return grouped(sim, bins, tracer_moments, family, sound, diagnostics=family == "gas" and diagnostics)


def tracer_moments(
    sim: SimSnap, bins: ParticleInputs, family: str, sound_speed_field: str, *, diagnostics: bool = True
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


def velocity_anisotropy(sim: SimSnap, bins: ParticleInputs) -> dict[str, Any]:
    """Spherical velocity moments in shells after subtracting each mean stream."""
    result = _geometry(sim, bins, "r")
    xyz = _physical(sim, "pos", "kpc")
    radius = np.linalg.norm(xyz, axis=1)
    group = bins.model.particle_bin
    assert group is not None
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
