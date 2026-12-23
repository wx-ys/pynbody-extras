"""Galaxy neighbours, centre separations and the gas around a moving target."""

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap
from scipy.spatial import cKDTree

from pynbodyext.calculate import Param, PropertyBase
from pynbodyext.util._integers import check_integer

from ._gas import gas_scalar
from ._neighbourhood import minimum_image
from .neighbours import NeighbourEnvironment
from .trajectories import ParticleTrajectories

__all__ = [
    "CenterOffset",
    "NeighbourDensity",
    "SatelliteEnvironment",
    "neighbour_density",
    "orbit_environment",
    "stripping_pressure",
]


def _positive(value: Any, name: str) -> float:
    if np.ndim(value) != 0 or np.asarray(value).dtype.kind not in "iuf" or not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a finite positive scalar.")
    return float(value)


def _vector(value: Any, name: str) -> np.ndarray:
    v = np.asarray(value, dtype=float)
    if v.shape != (3,) or not np.isfinite(v).all():
        raise ValueError(f"{name} must be a finite three-vector.")
    return v


def _physical(value: Any, target: str, **context: float) -> Any:
    if isinstance(value, str | units.UnitBase):
        return units.Unit(value).ratio(target, **context)
    if units.has_unit(value):
        return np.asarray(value, dtype=float) * value.units.ratio(target, **context)
    return value


def neighbour_density(
    positions: Any, k: int = 5, *, box_size: Any = None, mean_density: Any = None, projection: str | None = None
) -> dict[str, Any]:
    """Measure k/V or k/A around every row of a galaxy catalogue.

    Parameters
    ----------
    positions : array-like or NeighbourEnvironment
        Finite (N, 3) tracer positions in physical kpc or previously ranked distances.
    k : int
        Positive neighbour order, default 5.
    box_size : scalar, optional
        Cubic periodic side in kpc. Omit for a nonperiodic query or measured distances.
    mean_density : scalar, optional
        Reference number per cubic or square kpc for the overdensity.
    projection : {'x', 'y', 'z'}, optional
        Line of sight. Omit for a spherical aperture.

    Returns
    -------
    dict
        Distance in kpc, number_density in kpc^-3 or kpc^-2, mean_density and dimensionless
        overdensity. An unknown reference gives NaN overdensity.

    See Also
    --------
    neighbour_environment : Preselect targets and a distinct neighbour catalogue.

    Notes
    -----
    At distance R to the kth neighbour the density is 3k/(4 pi R^3) in space or k/(pi R^2) on a
    plane. The contrast is density/mean_density - 1. No edge correction is made for a finite
    nonperiodic survey.

    Input is (N,3) in physical kpc or a convertible SimArray. Projection
    drops the named line of sight. The query itself is excluded. Coincident
    neighbours count, but zero radius and insufficient samples give NaN
    densities. In a periodic cube of side L containing N tracers the default
    mean is N/L**3 in space or N/L**2 in projection.
    Without a box supply mean_density in kpc^-3 (projected kpc^-2) for delta.

    Alternatively pass a NeighbourEnvironment with order k already measured.
    Keep the original projection, omit box_size and provide the appropriate
    mean density for the selected reference population and depth.

    Examples
    --------
    >>> import numpy as np
    >>> from pynbodyext.properties import neighbour_density
    >>> out = neighbour_density([[0, 0, 0], [1, 0, 5]], 1, projection="z")
    >>> assert np.allclose(out["number_density"], 1 / np.pi)
    """
    check_integer(k, "k")
    if projection not in (None, "x", "y", "z"):
        raise ValueError("projection must be x, y, z or None.")
    if isinstance(positions, NeighbourEnvironment):
        if box_size is not None:
            raise ValueError("A measured catalogue already includes its box geometry.")
        if k not in positions.distances:
            raise ValueError(f"Missing neighbour order {k} in the measured catalogue.")
        ranked = positions.distances[k]
        context = ranked.conversion_context() if isinstance(ranked, SimArray) else {}
        distance = np.asarray(_physical(ranked, "kpc", **context), dtype=float)
        return _density_from_distance(distance, k, 3 if projection is None else 2, mean_density, context)
    context = positions.conversion_context() if hasattr(positions, "conversion_context") else {}
    coords = np.asarray(_physical(positions, "kpc", **context), dtype=float)
    if coords.ndim != 2 or coords.shape[1] != 3 or not np.isfinite(coords).all():
        raise ValueError("positions must contain finite rows of three coordinates.")
    if projection is not None:
        coords = np.delete(coords, "xyz".index(projection), axis=1)
    n, dim = coords.shape
    if box_size is not None:
        box_size = _positive(_physical(box_size, "kpc", **context), "box_size")
        coords = coords % box_size
        coords[coords >= box_size] = 0
        if mean_density is None and n:
            mean_density = n / box_size**dim
    distance = np.full(n, np.nan)
    if n > k:
        # Request only the final order statistic, even for large k.
        distance = cKDTree(coords, boxsize=box_size).query(coords, k=[int(k) + 1])[0][:, 0]
    return _density_from_distance(distance, k, dim, mean_density, context)


def _density_from_distance(
    distance: np.ndarray, k: int, dim: int, mean_density: Any, context: dict[str, Any]
) -> dict[str, Any]:
    target = f"kpc^-{dim}"
    mean = np.nan if mean_density is None else _positive(_physical(mean_density, target, **context), "mean_density")
    volume = (4 * np.pi / 3 if dim == 3 else np.pi) * distance**dim
    density = np.divide(k, volume, out=np.full_like(distance, np.nan), where=volume > 0)
    return {
        "distance": SimArray(distance, "kpc"),
        "number_density": SimArray(density, target),
        "overdensity": SimArray(density / mean - 1, "1"),
        "mean_density": SimArray(mean, target),
    }


@PropertyBase.dataclass
class NeighbourDensity(PropertyBase[dict[str, Any]]):
    """Apply neighbour_density to the current selection of tracer positions.

    Parameters
    ----------
    k : int
        Positive rank of the neighbour, default five.
    box_size : scalar or calculator, optional
        Periodic side in kpc. Omit for open boundaries.
    mean_density : scalar or calculator, optional
        Reference number density per cubic or square kpc.
    projection : str, optional
        Drop x, y or z for a projected surface density.

    Returns
    -------
    dict
        calc(sim) and calc.run(sim).value return distance in kpc, number_density, mean_density and
        dimensionless overdensity per tracer.

    See Also
    --------
    neighbour_density : Use aligned positions directly or reuse ranked distances.

    Notes
    -----
    Each selected position contributes one tracer regardless of mass. At kth distance r, divide
    k by 4 pi r^3 / 3 or by pi r^2 in projection. Zero r and insufficient neighbours give NaN
    densities.

    Examples
    --------
    Use a gas snapshot named gas with two particles on the x axis at
    0 and 1 kpc. Their masses are 1 and 2 Msol, temperatures 10000 K,
    densities equal, x velocities +3 and -3 km/s and IDs consecutive.

    >>> from pynbodyext.properties import NeighbourDensity
    >>> env = NeighbourDensity(k=1)(gas)
    >>> assert list(env["distance"]) == [1, 1]
    """

    signature_name = "pynbodyext.properties.NeighbourDensity"

    k: int = 5
    box_size: Param[Any] = Param(default=None, target_units="kpc", kw_only=True)
    mean_density: Param[Any] = Param(default=None, kw_only=True)
    projection: str | None = Param.static(default=None, kw_only=True)

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, Any]:
        """Estimate tracer density and overdensity from the distance to each tracer's kth neighbour."""
        return neighbour_density(
            sim["pos"],
            params.k,
            box_size=params.box_size,
            mean_density=params.mean_density,
            projection=params.projection,
        )


@PropertyBase.dataclass
class CenterOffset(PropertyBase[dict[str, Any]]):
    """Offset from the potential minimum (or supplied kpc point) to peak gas density.

    Parameters
    ----------
    reference : vector or calculator, optional
        Reference position in kpc. Omit to use the selected minimum of stored phi.
    scale : scalar or calculator, optional
        Positive normalizing length in kpc.
    box_size : scalar or calculator, optional
        Periodic cubic side length in kpc.
    density_field : str
        Gas density field convertible to g/cm^3, default rho.

    Returns
    -------
    dict
        calc(sim) and calc.run(sim).value return center, peak, offset and distance in kpc and
        optionally normalized_distance. Without gas the peak and offset are NaN.

    See Also
    --------
    SatelliteEnvironment : Sample ambient gas at a chosen position.

    Notes
    -----
    Subtract the reference from the position of maximum gas density and take the norm after
    applying any minimum-image correction.

    Ties use the first particle in selection order. The optional scale
    normalizes the Euclidean separation. All bare lengths are physical kpc.

    Examples
    --------
    Use a gas snapshot named gas with two particles on the x axis at
    0 and 1 kpc. Their masses are 1 and 2 Msol, temperatures 10000 K,
    densities equal, x velocities +3 and -3 km/s and IDs consecutive.

    >>> from pynbodyext.properties import CenterOffset
    >>> result = CenterOffset(reference=(1., 0., 0.), scale=2.)(gas)
    >>> assert float(result["normalized_distance"]) == 0.5
    """

    signature_name = "pynbodyext.properties.CenterOffset"

    reference: Param[Any] = Param(default=None, target_units="kpc", kw_only=True)
    scale: Param[Any] = Param(default=None, target_units="kpc", kw_only=True)
    box_size: Param[Any] = Param(default=None, target_units="kpc", kw_only=True)
    density_field: str = Param.static(default="rho", kw_only=True)

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, Any]:
        """Measure the separation between the gas density peak and the supplied centre or potential minimum."""
        center = peak = np.full(3, np.nan)
        if params.reference is not None:
            center = _vector(params.reference, "reference")
        elif len(sim):
            with sim.lazy_derive_off:
                phi = np.asarray(sim["phi"])
            if phi.shape != (len(sim),) or not np.isfinite(phi).all():
                raise ValueError("phi must contain finite scalar potentials.")
            center = _vector(sim["pos"][np.argmin(phi)].in_units("kpc"), "potential minimum")
        gas = sim.gas
        if len(gas):
            rho = gas_scalar(gas, params.density_field, "g cm^-3")
            peak = _vector(gas["pos"][np.argmax(rho)].in_units("kpc"), "density peak")
        delta = minimum_image(peak - center, params.box_size)
        distance = np.linalg.norm(delta)
        result = {
            "center": SimArray(center, "kpc"),
            "peak": SimArray(peak, "kpc"),
            "offset": SimArray(delta, "kpc"),
            "distance": SimArray(distance, "kpc"),
        }
        if params.scale is not None:
            result["normalized_distance"] = SimArray(distance / _positive(params.scale, "scale"), "1")
        return result


def stripping_pressure(gas_surface_density: SimArray, stellar_surface_density: SimArray) -> SimArray:
    """Thin stellar sheet estimate 2 pi G Sigma_gas Sigma_star, face-on.

    Parameters
    ----------
    gas_surface_density : SimArray
        Finite gas column mass per area in a face-on aperture.
    stellar_surface_density : SimArray
        Nonnegative stellar surface density in matching apertures.

    Returns
    -------
    SimArray
        Restoring pressure in dyn/cm^2 over the broadcast shape.

    See Also
    --------
    SatelliteEnvironment : Compare this estimate with the measured ram pressure.

    Notes
    -----
    Multiply gas column mass by the vertical field 2 pi G Sigma_star of an ideal thin stellar
    sheet. The approximation omits disc thickness and additional gravitational components.

    Examples
    --------
    >>> from pynbody.array import SimArray
    >>> from pynbodyext.properties import stripping_pressure
    >>> sigma = SimArray([0., 1.], "g cm^-2")
    >>> pressure = stripping_pressure(sigma, sigma)
    >>> assert pressure[0] == 0 and pressure[1] > 0
    """
    gas, star = (
        np.asarray(field.in_units("g cm^-2"), dtype=float) for field in (gas_surface_density, stellar_surface_density)
    )
    if any(not np.isfinite(x).all() or np.any(x < 0) for x in (gas, star)):
        raise ValueError("Surface densities must be nonnegative and finite.")
    return SimArray(2 * np.pi * units.G.in_units("cm^3 g^-1 s^-2") * gas * star, "dyn cm^-2")


_AMBIENT = {
    "density": "g cm^-3",
    "temperature": "K",
    "gas_velocity": "km s^-1",
    "relative_velocity": "km s^-1",
    "relative_speed": "km s^-1",
    "ram_pressure": "dyn cm^-2",
}


@PropertyBase.dataclass
class SatelliteEnvironment(PropertyBase[dict[str, Any]]):
    """Sample gas in [inner_radius, radius) around one moving object.

    Parameters
    ----------
    radius : scalar or calculator
        Exclusive outer radius in physical kpc.
    inner_radius : scalar or calculator
        Inclusive inner radius in kpc, default zero.
    position : vector or calculator
        Target xyz position in kpc, default origin.
    velocity : vector or calculator
        Target xyz velocity in km/s, default zero.
    box_size : scalar or calculator, optional
        Periodic box length in kpc.
    restoring_pressure : scalar or calculator, optional
        Positive pressure in dyn/cm^2 for a stripping ratio.
    temperature_field : str
        Gas temperature column in convertible units, default temp.

    Returns
    -------
    dict
        calc(sim) and calc.run(sim).value give count, density, temperature, velocities and
        ram_pressure in dyn/cm^2. Empty or zero-mass samples have undefined gas properties.

    See Also
    --------
    stripping_pressure : Supply an approximate restoring pressure.

    Notes
    -----
    Supply gas pos, vel, mass, positive rho and temperature. Estimate rho_eff = sum(m) /
    sum(m/rho) and P_ram = rho_eff * |velocity - gas_velocity|^2 in cgs.

    Supply a common frame in physical kpc and km/s or convertible units.
    Select host gas, excluding bound satellite material as appropriate.
    Density is mass over occupied particle volume, temperature and bulk
    velocity are mass weighted. Relative velocity is target minus gas.
    The optional restoring pressure is in dyn/cm². A ratio above one is
    a stripping criterion, not a mass-loss rate.

    Examples
    --------
    Use a gas snapshot named gas with two particles on the x axis at
    0 and 1 kpc. Their masses are 1 and 2 Msol, temperatures 10000 K,
    densities equal, x velocities +3 and -3 km/s and IDs consecutive.

    >>> from pynbodyext.properties import SatelliteEnvironment
    >>> sample = SatelliteEnvironment(2.)(gas)
    >>> assert sample["count"] == 2 and float(sample["gas_velocity"][0]) == -1
    """

    signature_name = "pynbodyext.properties.SatelliteEnvironment"

    radius: Param[Any] = Param(target_units="kpc")
    inner_radius: Param[Any] = Param(default=0.0, target_units="kpc", kw_only=True)
    position: Param[Any] = Param(default=(0.0, 0.0, 0.0), target_units="kpc", kw_only=True)
    velocity: Param[Any] = Param(default=(0.0, 0.0, 0.0), target_units="km s^-1", kw_only=True)
    box_size: Param[Any] = Param(default=None, target_units="kpc", kw_only=True)
    restoring_pressure: Param[Any] = Param(default=None, target_units="dyn cm^-2", kw_only=True)
    temperature_field: str = Param.static(default="temp", kw_only=True)

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, Any]:
        """Measure local gas density, relative motion and ram pressure around the moving satellite."""
        outer = _positive(params.radius, "radius")
        inner = params.inner_radius
        if np.ndim(inner) or not 0 <= inner < outer:
            raise ValueError("Require 0 <= inner_radius < radius.")
        position = _vector(params.position, "position")
        velocity = _vector(params.velocity, "velocity")
        gas = sim.gas
        delta = minimum_image(np.asarray(gas["pos"].in_units("kpc"), dtype=float) - position, params.box_size)
        if not np.isfinite(delta).all():
            raise ValueError("Gas positions must be finite.")
        distance = np.linalg.norm(delta, axis=1)
        local = gas[(distance >= inner) & (distance < outer)]
        density = temperature = np.nan
        bulk = np.full(3, np.nan)
        if len(local):
            mass = gas_scalar(local, "mass", "g")
            if mass.sum() > 0:
                density = mass.sum() / (mass / gas_scalar(local, "rho", "g cm^-3", positive=True)).sum()
                temperature = np.average(gas_scalar(local, params.temperature_field, "K"), weights=mass)
                velocities = np.asarray(local["vel"].in_units("km s^-1"), dtype=float)
                if not np.isfinite(velocities).all():
                    raise ValueError("Gas velocities must be finite.")
                bulk = np.average(velocities, axis=0, weights=mass)
        relative = velocity - bulk
        speed = np.linalg.norm(relative)
        ram = density * (speed * 1e5) ** 2
        values = (density, temperature, bulk, relative, speed, ram)
        result: dict[str, Any] = {
            name: SimArray(v, unit) for (name, unit), v in zip(_AMBIENT.items(), values, strict=True)
        }
        result["count"] = len(local)
        if params.restoring_pressure is not None:
            pressure = _positive(params.restoring_pressure, "restoring_pressure")
            result["stripping_ratio"] = SimArray(ram / pressure, "1")
        return result


def orbit_environment(
    tracks: ParticleTrajectories,
    snapshots: Mapping[int, SimSnap] | Callable[[int], SimSnap | None],
    radius: Any,
    *,
    query_index: int = 0,
    inner_radius: Any = 0.0,
    box_size: Any = None,
    temperature_field: str = "temp",
) -> dict[str, Any]:
    """Sample one trajectory row in matching frames without interpolating gaps.

    Parameters
    ----------
    tracks : ParticleTrajectories
        Positions and velocities in a fixed frame convention.
    snapshots : mapping or callable
        Gas snapshots by number in the matching frame.
    radius : scalar
        Exclusive sampling radius in kpc.
    query_index : int
        Zero-based track row, default first.
    inner_radius : scalar
        Inclusive inner exclusion boundary in kpc, default zero.
    box_size : scalar, optional
        Common periodic side length in kpc.
    temperature_field : str
        Gas temperature field, default temp.

    Returns
    -------
    dict
        Snapshot-ordered count, gas properties, relative velocities and ram pressure with reasons
        marking unavailable samples.

    See Also
    --------
    trajectory_environment : Sample all track rows by local interpolation.

    Notes
    -----
    Each observed position and velocity feeds SatelliteEnvironment. Its density uses occupied
    volume, and ram pressure uses the squared target speed relative to mass-weighted gas motion.

    Supply a snapshot mapping or a loader returning a gas view or None.
    Bare lengths use kpc. One snapshot is requested at a time. The output
    keeps the trajectory's snapshot order and distinguishes absent targets,
    unavailable gas inputs, empty shells and shells with no gas mass.

    Examples
    --------
    Use a gas snapshot named gas with two particles on the x axis at
    0 and 1 kpc. Their masses are 1 and 2 Msol, temperatures 10000 K,
    densities equal, x velocities +3 and -3 km/s and IDs consecutive.

    The ParticleSample value frame holds one target at the origin.

    >>> from pynbodyext.properties import orbit_environment, particle_trajectories
    >>> result = orbit_environment(particle_trajectories({1: frame}), {1: gas}, 2)
    >>> assert result["count"][0] == 2 and result["reasons"][0] is None
    """
    check_integer(query_index, "query_index", minimum=0)
    if query_index >= len(tracks.ids):
        raise IndexError("query_index is outside the set of tracked IDs.")
    n = len(tracks.snapshots)
    out: dict[str, Any] = {
        name: SimArray(np.full((n, 3) if name.endswith("velocity") else n, np.nan), unit)
        for name, unit in _AMBIENT.items()
    }
    out["count"] = np.zeros(n, dtype=int)
    reasons = list(tracks.reasons)
    for i, snap in enumerate(tracks.snapshots):
        if reasons[i] is not None or not tracks.present[i, query_index]:
            reasons[i] = reasons[i] or "absent"
            continue
        sim = snapshots(snap) if callable(snapshots) else snapshots.get(snap)
        if sim is None:
            reasons[i] = "missing_snapshot"
            continue
        sample = SatelliteEnvironment(
            radius,
            inner_radius=inner_radius,
            box_size=box_size,
            temperature_field=temperature_field,
            position=tracks.position[i, query_index],
            velocity=tracks.velocity[i, query_index],
        )(sim)
        for key in out:
            out[key][i] = sample[key]
        if not sample["count"]:
            reasons[i] = "empty"
        elif not np.isfinite(sample["density"]):
            reasons[i] = "zero_mass"
    out.update(snapshots=tracks.snapshots, particle_id=tracks.ids[query_index], reasons=tuple(reasons))
    return out
