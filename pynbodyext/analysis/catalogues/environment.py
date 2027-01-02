"""Galaxy neighbours, centre separations and the gas around a moving target."""

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap

from pynbodyext._assembly import builtin_calculator
from pynbodyext.analysis.histories.trajectories import ParticleTrajectories, validate_tracks
from pynbodyext.kernels.environment import (
    _AMBIENT,
    _density_from_distance,
    _density_from_positions,
    _validate_neighbours,
)
from pynbodyext.kernels.neighbourhood import _physical
from pynbodyext.util._integers import check_integer

from .neighbours import NeighbourEnvironment

__all__ = ["neighbour_density", "orbit_environment", "stripping_pressure"]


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
        Line of sight. Omit for a spherical aperture on raw positions
        or to inherit the original geometry of measured ranks.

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
    A supplied projection must match. Omit box_size and provide the appropriate
    mean density for the selected reference population and depth.

    Examples
    --------
    >>> import numpy as np
    >>> from pynbodyext.properties import neighbour_density
    >>> out = neighbour_density([[0, 0, 0], [1, 0, 5]], 1, projection="z")
    >>> assert np.allclose(out["number_density"], 1 / np.pi)
    """
    _validate_neighbours(k, projection)
    if isinstance(positions, NeighbourEnvironment):
        if box_size is not None:
            raise ValueError("A measured catalogue already includes its box geometry.")
        if k not in positions.distances:
            raise ValueError(f"Missing neighbour order {k} in the measured catalogue.")
        axis = positions.sightline_axis
        measured = None if axis is None else "xyz"[axis]
        if projection is not None and projection != measured:
            raise ValueError("The projection conflicts with the measured neighbour geometry.")
        projection = measured
        ranked = positions.distances[k]
        context = ranked.conversion_context() if isinstance(ranked, SimArray) else {}
        distance = np.asarray(_physical(ranked, "kpc", **context), dtype=float)
        return _density_from_distance(distance, k, 3 if projection is None else 2, mean_density, context)
    return _density_from_positions(positions, k, box_size=box_size, mean_density=mean_density, projection=projection)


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
    >>> sigma = SimArray([0.0, 1.0], "g cm^-2")
    >>> pressure = stripping_pressure(sigma, sigma)
    >>> assert pressure[0] == 0 and pressure[1] > 0
    """
    gas, star = (
        np.asarray(field.in_units("g cm^-2"), dtype=float) for field in (gas_surface_density, stellar_surface_density)
    )
    if any(not np.isfinite(x).all() or np.any(x < 0) for x in (gas, star)):
        raise ValueError("Surface densities must be nonnegative and finite.")
    return SimArray(2 * np.pi * units.G.in_units("cm^3 g^-1 s^-2") * gas * star, "dyn cm^-2")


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
    This measurement requires target velocities. Each observed position and
    velocity feeds SatelliteEnvironment. Its density uses occupied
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
    validate_tracks(tracks)
    if tracks.velocity is None:
        raise ValueError("Measuring the orbital environment requires particle velocities.")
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
    sampler = None
    for i, snap in enumerate(tracks.snapshots):
        if reasons[i] is not None or not tracks.present[i, query_index]:
            reasons[i] = reasons[i] or "absent"
            continue
        sim = snapshots(snap) if callable(snapshots) else snapshots.get(snap)
        if sim is None:
            reasons[i] = "missing_snapshot"
            continue
        if sampler is None:
            sampler = builtin_calculator("pynbodyext.properties.SatelliteEnvironment")
        sample = sampler(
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
