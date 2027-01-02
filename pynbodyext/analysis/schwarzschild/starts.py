"""Observed initial conditions and launch surfaces for a fixed or uniformly rotating figure."""

from __future__ import annotations

from collections.abc import Mapping  # noqa: TC003 - public population tags
from typing import TYPE_CHECKING, Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap

from pynbodyext.analysis.orbits import PreparedOrbitField, figure_vectors
from pynbodyext.analysis.potential import PotentialModel, _CompiledPotential, _ParticleField
from pynbodyext.analysis.stellar import StellarComponents, StellarFeatures
from pynbodyext.analysis.stellar_features import stellar_ids
from pynbodyext.calculate.store.codec import ValueCodec
from pynbodyext.calculate.store.measurements import Measurement
from pynbodyext.kernels.orbit_units import ENERGY, FREQUENCY, MOMENTUM, SPEED, TIME, physical, vectors
from pynbodyext.util._integers import as_integer
from pynbodyext.util.arrays import integer_ids, scalar_in_units

from .storage import OrbitStorage


def weight_vector(value: Any, identity: str, valid: np.ndarray) -> np.ndarray:
    """Check ordered column identity, admissible support and weight units."""
    if isinstance(value, Measurement):
        if value.get("library_signature") != identity:
            raise ValueError("Weights belong to a different orbit library.")
        value = value["weights"]
    w = physical(value, "Msol", "weights")
    if w.shape != valid.shape or np.any(w < 0) or np.any(w[~valid] != 0) or not np.isfinite(w.sum()):
        raise ValueError("Use one nonnegative mass per orbit and zero for invalid columns.")
    return w


class OrbitStarts(OrbitStorage, Measurement):
    """Inertial initial conditions and source provenance in integration order.

    Attributes
    ----------
    position, velocity : SimArray
        Cartesian arrays (N, 3) in kpc and km/s.
    ids : ndarray or None
        Original integer tracer keys. Multiple draws can share a key.
    parent, duplicate_of : ndarray
        Original draw or launch row and index of the first identical phase point.
    tags : dict
        Fixed population labels in orbit order.
    settings : dict
        Sampling rule, including the frame for systematic starts.

    See Also
    --------
    orbit_starts : Draw rows from a snapshot or a stellar measurement.
    start_space : Choose launches on energy or Jacobi surfaces.

    Notes
    -----
    These rows carry no fitted masses. A common parent can define a bundle
    with fixed relative weights. A duplicated row supplies no new evidence.

    Examples
    --------
    >>> from pynbodyext.analysis.schwarzschild import orbit_starts
    >>> s = orbit_starts([[1, 0, 0]] * 2, [[0, 60, 0]] * 2)
    >>> s.duplicate_of.tolist()
    [0, 0]
    """

    if TYPE_CHECKING:
        position: SimArray
        velocity: SimArray
        ids: np.ndarray | None
        parent: np.ndarray
        duplicate_of: np.ndarray
        tags: dict[str, SimArray]
        settings: dict[str, Any]


def _starts(
    q: np.ndarray,
    v: np.ndarray,
    parent: np.ndarray,
    settings: dict[str, Any],
    ids: np.ndarray | None,
    tags: dict[str, Any],
    duplicates: str,
) -> OrbitStarts:
    if duplicates not in ("keep", "error"):
        raise ValueError("duplicates must be keep or error.")
    if (
        not len(q)
        or q.shape != (len(q), 3)
        or v.shape != q.shape
        or not np.isfinite(q).all()
        or not np.isfinite(v).all()
    ):
        raise ValueError("Supply matching finite, nonempty initial conditions (N, 3).")
    _, first, inverse = np.unique(np.column_stack((q, v)), axis=0, return_index=True, return_inverse=True)
    if len(first) < len(q) and duplicates == "error":
        raise ValueError("Duplicate initial conditions.")
    return OrbitStarts(
        position=SimArray(q, "kpc"),
        velocity=SimArray(v, SPEED),
        ids=ids,
        parent=parent,
        duplicate_of=first[inverse.ravel()],
        tags=tags,
        settings=dict(settings, duplicates=duplicates),
    )


def population_tags(tags: Mapping[str, Any] | None, n: int, rows: np.ndarray) -> dict[str, SimArray]:
    """Select explicitly supplied age and linear abundance in the same order as the launches."""
    result = {}
    for key, data in (tags or {}).items():
        if key not in ("age", "metallicity"):
            raise ValueError("Population tags must be age or metallicity.")
        unit = "Gyr" if key == "age" else "1"
        values = physical(data, unit, key)
        if values.shape != (n,) or np.any(values < 0):
            raise ValueError(f"Supply one nonnegative {key} per input row.")
        result[key] = SimArray(values[rows], unit)
    return result


def orbit_starts(
    position: Any,
    velocity: Any = None,
    *,
    ids: Any = None,
    id_field: str | None = "iord",
    count: int | None = None,
    replace: bool = False,
    seed: int = 0,
    tags: Mapping[str, Any] | None = None,
    duplicates: str = "keep",
) -> OrbitStarts:
    """Draw tracers from a centred snapshot, a stellar measurement or explicit phase points.

    Parameters
    ----------
    position, velocity : array-like or measurement
        Inertial kpc and km/s vectors. Omit velocity with a snapshot,
        StellarFeatures or StellarComponents. Use the field's rest frame.
    ids, id_field : array-like and str, optional
        Explicit original integer keys for array input or snapshot ID column.
        Set id_field=None only for a selection without identifiers.
    count, replace, seed : int, bool and int, optional
        By default preserve input order. Otherwise sample uniformly by row,
        without replacement unless requested. No implicit mass weighting.
    tags : mapping, optional
        Age in Gyr and/or metallicity as a linear abundance, in input order.
    duplicates : {"keep", "error"}, default "keep"
        Flag or reject repeated phase points.

    Returns
    -------
    OrbitStarts
        Detached initial rows with their parent indices and exact provenance.

    See Also
    --------
    start_space : Construct a library without observed phase points.
    build_library : Integrate these starts in the chosen field.

    Notes
    -----
    A stellar decomposition supplies coordinates and identifiers only.
    Choose the stellar population and remove wind tracers before sampling.

    Examples
    --------
    >>> from pynbodyext.analysis.schwarzschild import orbit_starts
    >>> orbit_starts([1, 0, 0], [0, 80, 0]).parent.tolist()
    [0]
    """
    seed = as_integer(seed, "seed", 0)
    if not isinstance(replace, bool) or (replace and count is None):
        raise ValueError("Use a boolean replace and specify count when resampling.")
    context: dict[str, float] = {}
    if isinstance(position, StellarComponents):
        position = position.features
    source = "array"
    frame = None
    if isinstance(position, (SimSnap, StellarFeatures)):
        if velocity is not None or ids is not None:
            raise ValueError("Snapshot and stellar inputs carry their own velocities and IDs.")
        if isinstance(position, SimSnap):
            source = "snapshot"
            context = dict(position.conversion_context())
            ids = None if id_field is None else stellar_ids(position, id_field)
            position, velocity = position["pos"], position["vel"]
            if not units.has_unit(position) or not units.has_unit(velocity):
                raise ValueError("Snapshot pos and vel require units.")
        else:
            source = "stellar"
            frame = {key: position[key].copy() for key in ("center", "bulk_velocity", "axis")}
            frame["box_size"] = position["box_size"]
            id_field = position.id_field
            ids, position, velocity = position.ids, position.position, position.velocity
    else:
        id_field = None
    q = np.atleast_2d(vectors(position, "kpc", "position", context))
    v = np.atleast_2d(vectors(velocity, SPEED, "velocity", context))
    if q.ndim != 2 or q.shape != v.shape or not len(q):
        raise ValueError("Supply matching nonempty position and velocity vectors.")
    rows = np.arange(len(q))
    if count is not None:
        rows = np.random.default_rng(seed).choice(len(q), as_integer(count, "count"), replace=replace)
    if ids is not None:
        keys = integer_ids(ids, "ids", unique=True)
        if keys.shape != (len(q),):
            raise ValueError("Supply one ID per input row.")
        ids = keys[rows]
    settings = {
        "source": source,
        "source_frame": frame,
        "id_field": id_field,
        "count": count,
        "replace": replace,
        "seed": seed,
    }
    return _starts(q[rows], v[rows], rows, settings, ids, population_tags(tags, len(q), rows), duplicates)


def field_identity(potential: Any, field_id: str | None) -> str:
    """Identify a measured or particle model, then fall back to user callback labels."""
    if isinstance(potential, _CompiledPotential):
        potential = potential.source_model()
    if isinstance(potential, PotentialModel):
        if field_id is not None:
            raise ValueError("A PotentialModel supplies its own field identity.")
        return ValueCodec(portable_only=True).content_hash(potential)
    if field_id is not None and (not isinstance(field_id, str) or not field_id.strip()):
        raise ValueError("Use a nonempty field_id.")
    if isinstance(potential, _ParticleField):
        # A label can refine a prepared field's identity but cannot mask
        # a change in its physical sources, kernel or expansion.
        return ValueCodec(portable_only=True).content_hash(("particle-field-v1", potential.identity, field_id))
    if field_id is not None:
        return field_id
    obj = potential if hasattr(potential, "__qualname__") else type(potential)
    return f"callback:{obj.__module__}.{obj.__qualname__}"


def rotation(pattern_speed: Any, phase: Any, start: Any) -> tuple[float, float, float]:
    """Normalize one figure clock for launches, integration and replay."""
    return (
        scalar_in_units(pattern_speed, FREQUENCY, "pattern_speed"),
        scalar_in_units(phase, "rad", "phase"),
        scalar_in_units(start, TIME, "start"),
    )


def _axisymmetric(model: Any) -> bool:
    if not isinstance(model, PotentialModel):
        return False
    for c in model.components:
        a = c["coefficients"]
        if c["kind"] == "scf":
            angular = np.arange(a.shape[1])
            if np.any(a[:, np.floor(np.sqrt(angular)) ** 2 != angular]):
                return False
        elif np.any(a[..., 1:]):
            return False
    return True


def _speed(square: np.ndarray, scale: np.ndarray) -> np.ndarray:
    if np.any(square < -32 * np.finfo(float).eps * scale):
        raise ValueError("Forbidden launch point for the specified energy and angular momentum.")
    return np.sqrt(np.maximum(square, 0))


def _launch_velocity(
    potential: Any,
    pos: np.ndarray,
    levels: np.ndarray,
    parent: np.ndarray,
    n: int,
    omega: float,
    angular: np.ndarray | None,
    tilt: np.ndarray | None,
    unit: np.ndarray | None,
    rng: np.random.Generator,
) -> np.ndarray:
    """Complete the velocity sphere or meridional circle at the requested Jacobi integral."""
    phi, _ = PreparedOrbitField(potential).evaluate(pos)
    r = np.hypot(pos[:, 0], pos[:, 1])
    speed2 = 2 * (levels - phi) + (omega * r) ** 2
    scale = 2 * (abs(levels) + abs(phi)) + (omega * r) ** 2
    if angular is None:
        u = rng.normal(size=pos.shape) if unit is None else np.broadcast_to(unit, (n, 3))[parent]
        length = np.linalg.norm(u, axis=1)
        if np.any(length == 0):
            raise ValueError("A launch direction must be nonzero.")
        v = u * (_speed(speed2, scale) / length)[:, None]
        v[:, 0] -= omega * pos[:, 1]
        v[:, 1] += omega * pos[:, 0]
    else:
        if np.any(r == 0):
            raise ValueError("An axial angular momentum launch requires positive cylindrical radius.")
        vphi = np.broadcast_to(angular, (n,))[parent] / r
        tangential = (vphi - omega * r) ** 2
        meridian = _speed(speed2 - tangential, scale + tangential)
        alpha = rng.uniform(0, 2 * np.pi, len(r)) if tilt is None else np.broadcast_to(tilt, (n,))[parent]
        vr = meridian * np.cos(alpha)
        x, y = pos[:, 0] / r, pos[:, 1] / r
        v = np.column_stack((vr * x - vphi * y, vr * y + vphi * x, meridian * np.sin(alpha)))
    return v


def start_space(
    potential: Any,
    position: Any,
    energy: Any,
    *,
    lz: Any = None,
    angle: Any = None,
    direction: Any = None,
    pattern_speed: Any = 0.0,
    phase: Any = 0.0,
    start: Any = 0.0,
    dither: int = 1,
    jitter: Any = 0.0,
    azimuths: int = 1,
    seed: int = 0,
    tags: Mapping[str, Any] | None = None,
    duplicates: str = "keep",
    field_id: str | None = None,
) -> OrbitStarts:
    """Launch orbits at specified energy or Jacobi values without a six-dimensional catalogue.

    Parameters
    ----------
    potential : PotentialModel or callable
        Field in its own Cartesian axes, as for integrate_orbit.
    position, energy : array-like
        Figure-frame sites in kpc and energy in (km/s)². For nonzero
        pattern speed supply E - Omega Lz. Use one row per launch or
        broadcast a single site or energy over the other coordinates.
    lz, angle : array-like, optional
        Initial inertial Lz in kpc km/s and meridional velocity angle from
        outward to +z in radians. Omit angle for uniform random directions
        on the allowed meridional circle.
    direction : array-like, optional
        Without lz, specify a rotating velocity direction instead of
        drawing uniformly on the sphere.
    pattern_speed, phase, start : scalar, optional
        Rigid speed about +z in km/s/kpc, phase at zero in radians, epoch
        in Myr. The integration must use the same clock.
    dither, jitter, azimuths, seed : optional
        Draw dither samples per site with uniform position offsets up to
        jitter kpc per axis. Recompute the available speed at each site.
        Additional azimuths require an axisymmetric expansion. Integrate
        each rotated launch independently. No velocity reversal is inferred.
    tags, duplicates : optional
        Population columns per site and duplicate policy as for orbit_starts.
    field_id : str, optional
        Stable version and parameters of a callback, repeated at integration.
        A prepared particle field includes its own source and solver
        identity with any label. Other callbacks default to a qualified name.

    Returns
    -------
    OrbitStarts
        Inertial starts with common parent indices for each bundle.

    See Also
    --------
    orbit_starts : Use measured positions and velocities.
    build_library : Integrate the ordered launches with one figure clock.

    Notes
    -----
    Lz is a launch coordinate in a general figure. Unreachable conditions
    raise an error so an incomplete sampling grid cannot pass silently.

    Examples
    --------
    >>> from pynbodyext.analysis.schwarzschild import start_space
    >>> def sphere(q):
    ...     return (q * q).sum(1) / 2, -q
    >>> start_space(sphere, [1, 0, 0], 1, lz=[1, -1]).velocity[:, 1].tolist()
    [1.0, -1.0]
    """
    model = field_identity(potential, field_id)
    omega, phi0, t0 = rotation(pattern_speed, phase, start)
    copies = as_integer(azimuths, "azimuths")
    repeat = as_integer(dither, "dither")
    seed = as_integer(seed, "seed", 0)
    width = scalar_in_units(jitter, "kpc", "jitter")
    if width < 0 or (copies > 1 and not _axisymmetric(potential)):
        raise ValueError("Use nonnegative jitter and multiple azimuths only for verified axisymmetric models.")
    if (direction is not None and lz is not None) or (angle is not None and lz is None):
        raise ValueError("Use direction alone, or lz with optional angle.")
    sites = np.atleast_2d(vectors(position, "kpc", "position"))
    levels = np.atleast_1d(physical(energy, ENERGY, "energy"))
    coords = [levels, *sites.T]
    angular = None if lz is None else np.atleast_1d(physical(lz, MOMENTUM, "lz"))
    tilt = None if angle is None else np.atleast_1d(physical(angle, "rad", "angle"))
    unit = None if direction is None else np.atleast_2d(vectors(direction, "1", "direction"))
    if angular is not None:
        coords.append(angular)
    if tilt is not None:
        coords.append(tilt)
    if unit is not None:
        coords.extend(unit.T)
    if sites.ndim != 2 or (unit is not None and unit.ndim != 2) or any(x.ndim != 1 for x in coords):
        raise ValueError("Supply scalar or one-dimensional launch coordinates.")
    (n,) = np.broadcast_shapes(*(x.shape for x in coords))
    parent = np.repeat(np.arange(n), repeat)
    rng = np.random.default_rng(seed)
    pos = np.broadcast_to(sites, (n, 3))[parent]
    if width:
        pos += rng.uniform(-width, width, pos.shape)
    levels = np.broadcast_to(levels, (n,))[parent]
    v = _launch_velocity(potential, pos, levels, parent, n, omega, angular, tilt, unit, rng)
    turn = 2 * np.pi * np.arange(copies) / copies

    def inertial(a: np.ndarray) -> np.ndarray:
        return figure_vectors(
            np.repeat(a, copies, axis=0), np.asarray(t0), omega, phi0 + np.tile(turn, len(a)), inverse=True
        )

    rows = np.repeat(parent, copies)
    settings = {
        "source": "start_space",
        "rotation": (omega, phi0, t0),
        "field": model,
        "dither": repeat,
        "jitter": width,
        "azimuths": copies,
        "seed": seed,
        "energy": levels[::repeat].copy(),
        "lz": None if angular is None else angular.copy(),
        "angle": None if tilt is None else tilt.copy(),
        "direction": None if unit is None else unit.copy(),
    }
    return _starts(inertial(pos), inertial(v), rows, settings, None, population_tags(tags, n, rows), duplicates)
