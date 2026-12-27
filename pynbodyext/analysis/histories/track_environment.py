"""Ambient fields along detached trajectories, phase residence and ram-pressure exposure."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, NamedTuple, TypeAlias

import numpy as np
from pynbody import units
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap
from scipy.spatial import cKDTree

from pynbodyext.calculate.study.table import SavedResultRef
from pynbodyext.kernels.catalogue import quantity_value
from pynbodyext.kernels.gas import kelvin_cuts, temperature_cuts as _temperature_cuts
from pynbodyext.kernels.grids import sample_grid
from pynbodyext.kernels.neighbourhood import minimum_image
from pynbodyext.kernels.sampling import _sample_sph
from pynbodyext.util._particle_fields import _read, coordinates
from pynbodyext.util._sph_inputs import particle_supports
from pynbodyext.util.arrays import box_length, integer_ids, scalar_in_units

from .timeline import snapshot_axis
from .trajectories import ParticleTrajectories, validate_tracks

__all__ = ["TrajectoryEnvironment", "trajectory_environment", "phase_residence"]

_Frame: TypeAlias = SimSnap | Mapping[str, Any]
_STANDARD = {"temp": "K", "rho": "g cm^-3", "vel": "km s^-1"}
_PRESSURE = "dyn cm^-2"


@dataclass(frozen=True, slots=True, eq=False)
class TrajectoryEnvironment:
    """Field arrays ordered by snapshot, target query, then vector component.

    Attributes
    ----------
    snapshots : tuple of int
        Increasing output numbers.
    ids : tuple of int
        Query identifiers of the targets.
    id_field : str
        Identifier field of the tracks.
    refs : tuple
        Saved target measurement reference or None per frame.
    present : ndarray
        Target presence by snapshot and query.
    method : str
        Ambient field sampling method.
    fields : dict
        Physical gas properties in the requested units.
    coverage : SimArray
        Dimensionless sampling support by snapshot and query.
    reasons : tuple
        Per-sample cause of incomplete or unavailable ambient data, otherwise None.
    relative_velocity : SimArray or None
        Target minus ambient velocity in km/s when both velocities are sampled.
    ram_pressure : SimArray or None
        Density times squared relative speed in dyn/cm² when both fields are sampled.
    distance : SimArray or None
        Nearest generator distance in kpc for nearest sampling.
    generator_ids : tuple or None
        Nearest generator ID per sample, with None for missing sites, only in nearest mode.

    See Also
    --------
    trajectory_environment : Sample the gas around each tracked target.
    phase_residence : Integrate exposure over valid intervals.

    Notes
    -----
    Check target presence separately from ambient support. A present target can be outside the
    measured gas volume.

    The original presence mask and receipts refer to tracked objects. For
    ambient measurements, reasons gives one status per snapshot and query.
    Coverage is the sum of volume-kernel weights for SPH, or one for a
    complete grid or nearest sample. No support gives zero and NaN fields.
    Partial grid samples have zero joint coverage but retain usable fields.

    Examples
    --------
    Use the ParticleSample result frame for a target at the origin and
    a gas snapshot gas with a generator at the origin.

    >>> from pynbodyext.properties import particle_trajectories, trajectory_environment
    >>> tracks = particle_trajectories({1: frame})
    >>> env = trajectory_environment(tracks, {1: gas}, method="nearest")
    >>> assert env.present[0, 0] and env.coverage[0, 0] == 1 and env.distance[0, 0] == 0
    """

    snapshots: tuple[int, ...]
    ids: tuple[int, ...]
    id_field: str
    refs: tuple[SavedResultRef | None, ...]
    present: np.ndarray
    method: str
    fields: dict[str, SimArray]
    coverage: SimArray
    reasons: tuple[tuple[str | None, ...], ...]
    relative_velocity: SimArray | None
    ram_pressure: SimArray | None
    distance: SimArray | None
    generator_ids: tuple[tuple[int | None, ...], ...] | None


def _nearest(gas: SimSnap, points: np.ndarray, box: float | None) -> tuple[np.ndarray, np.ndarray]:
    pos, scale = coordinates(gas, None)
    pos = pos * scale
    if box is not None:
        pos, points = (pos % box) % box, (points % box) % box
    tree = cKDTree(pos, boxsize=box)
    distances, index = tree.query(points, k=2)
    # Resolve exact ties by input order, including more than two coincident sites.
    for i in np.flatnonzero(distances[:, 0] == distances[:, 1]):
        radius = np.nextafter(distances[i, 0], np.inf)
        candidates = np.asarray(sorted(tree.query_ball_point(points[i], radius)))
        delta = minimum_image(pos[candidates] - points[i], box)
        index[i, 0] = candidates[np.argmin(np.sum(delta**2, axis=1))]
    return index[:, 0], distances[:, 0]


def _sph(
    gas: SimSnap, points: np.ndarray, fields: Mapping[str, str], smooth_field: str, box: float | None
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    # Stack physical components before interpolation. Their weights are identical.
    combined = np.empty((len(gas), len(fields) + 2 * ("vel" in fields)))
    start = 0
    columns: dict[str, int | slice] = {}
    for key, unit in fields.items():
        values = _read(gas, key, unit)[0]
        columns[key] = slice(start, start + 3) if key == "vel" else start
        if values.shape != combined[:, columns[key]].shape:
            raise ValueError(f"Unexpected particle field shape for {key}.")
        if key == "temp" and np.any(values < 0):
            raise ValueError("temp must be nonnegative.")
        combined[:, columns[key]] = values
        start += 3 if key == "vel" else 1
    sampled, coverage = _sample_sph(particle_supports(gas, smooth_field), points, combined, box, True)
    return {key: sampled[:, col] for key, col in columns.items()}, coverage


def _grid(grid: Mapping[str, Any], points: np.ndarray, fields: Mapping[str, str]) -> dict[str, np.ndarray]:
    axes = tuple(grid["axes"])
    if len(axes) != 3 or set(axes) != set("xyz"):
        raise ValueError("Provide a 3D Cartesian grid with the field arrays in bin order.")
    for name in ("temp", "rho"):
        if name in fields and np.any(np.asanyarray(grid[name]) < 0):
            raise ValueError(f"{name} must be nonnegative.")
    query = points[:, ["xyz".index(axis) for axis in axes]]
    return {name: np.asarray(sample_grid(grid, query, name).in_units(unit)) for name, unit in fields.items()}


class _Samples(NamedTuple):
    fields: dict[str, np.ndarray]
    coverage: np.ndarray
    distance: np.ndarray | None = None
    ids: list[int] | None = None


def _sample_frame(
    source: _Frame,
    points: np.ndarray,
    targets: Mapping[str, str],
    method: str,
    size: Any,
    smooth_field: str,
    id_field: str,
) -> _Samples | None:
    if method == "grid":
        if not isinstance(source, Mapping):
            raise ValueError("Grid sampling requires a mapping of fields and grid geometry.")
        return _Samples(_grid(source, points, targets), np.ones(len(points)))
    if not isinstance(source, SimSnap):
        raise ValueError("Particle sampling requires a snapshot or gas selection.")
    gas = source.gas
    if not len(gas):
        return None
    box = None if size is None else box_length(scalar_in_units(size, "kpc", "box_size", **gas.conversion_context()))
    if method == "nearest":
        chosen, dist = _nearest(gas, points, box)
        with gas.lazy_derive_off:
            ids = integer_ids(gas[id_field], id_field)[chosen].tolist()
        samples = {name: _read(gas, name, unit)[0][chosen] for name, unit in targets.items()}
        return _Samples(samples, np.ones(len(points)), dist, ids)
    return _Samples(*_sph(gas, points, targets, smooth_field, box))


def _targets(fields: Sequence[str] | Mapping[str, str]) -> dict[str, str]:
    if isinstance(fields, str) or not len(fields) or any(not isinstance(name, str) or not name for name in fields):
        raise ValueError("fields must supply nonempty field names.")
    targets = dict(fields) if isinstance(fields, Mapping) else {key: _STANDARD.get(key, "1") for key in fields}
    if len(targets) != len(fields):
        raise ValueError("Duplicate fields.")
    for name, unit in targets.items():
        if not isinstance(unit, str) or not unit:
            raise ValueError("Provide a physical unit string for each field.")
        if name in _STANDARD:
            units.Unit(unit).ratio(_STANDARD[name])
    return targets


def _relative_motion(
    velocity: SimArray | None, fields: Mapping[str, SimArray]
) -> tuple[SimArray | None, SimArray | None]:
    """Use each measured field independently of unrelated coverage gaps."""
    if velocity is None or "vel" not in fields:
        return None, None
    relative = velocity.in_units("km s^-1") - fields["vel"].in_units("km s^-1")
    if "rho" not in fields:
        return relative, None
    rho = np.asarray(fields["rho"].in_units("g cm^-3"))
    speed2 = np.sum(np.asarray(relative.in_units("cm s^-1")) ** 2, axis=-1)
    return relative, SimArray(rho * speed2, _PRESSURE)


def trajectory_environment(
    tracks: ParticleTrajectories,
    snapshots: Mapping[int, _Frame | None] | Callable[[int], _Frame | None],
    *,
    fields: Sequence[str] | Mapping[str, str] = ("temp", "rho", "vel"),
    method: str = "sph",
    box_size: Any = None,
    smooth_field: str = "smooth",
    id_field: str = "iord",
) -> TrajectoryEnvironment:
    """Gather external gas fields for all present target positions once per frame.

    Parameters
    ----------
    tracks : ParticleTrajectories
        Target positions in physical kpc and velocities in km/s.
    snapshots : mapping or callable
        Snapshot number to gas view, grid or None, in the track frame.
    fields : sequence or mapping
        Names or names mapped to output units. Defaults to temp, rho and vel.
    method : {'sph', 'nearest', 'grid'}
        Normalized gas interpolation by default, nearest generator or Cartesian interpolation.
    box_size : scalar or mapping, optional
        Physical cubic side in kpc, fixed or per snapshot, for particle methods.
    smooth_field : str
        SPH smoothing length column, default smooth.
    id_field : str
        Exact generator ID column for nearest sampling, default iord.

    Returns
    -------
    TrajectoryEnvironment
        Snapshot by query fields, coverage, reasons and optional relative velocity, pressure or
        generator diagnostics. Missing samples have NaN values.

    See Also
    --------
    phase_residence : Integrate sampled phases over supported intervals.

    Notes
    -----
    For target velocity v and local gas velocity u the ram pressure is rho * |v - u|^2. It
    depends on the gas reconstruction and on which gas was included.

    Supply snapshots or a loader in the same position and velocity frame as
    tracks. By default interpolate gas temperature, mass density and velocity
    with normalized SPH volume weights. Additional scalar fields default to
    dimensionless. Pass a name-to-unit mapping for explicit physical units.
    Relative velocity is target minus gas. With rho and vel, ram pressure
    equals the local density times the squared relative speed. For position-only
    tracks both derived quantities are None, even if ambient velocity is measured.

    Use method="nearest" to sample the closest gas generator, with distance
    in kpc and exact particle IDs from id_field. Ties use the first row.
    Voronoi membership requires a complete set of actual generator positions.
    Optional cubic box_size is in physical kpc or convertible units, and can
    be supplied per snapshot. Use method="grid" for Cartesian products with
    axes, edges and the requested arrays. These use the grid's own periodicity
    and trilinear interpolation. Vector components always follow xyz.

    Examples
    --------
    The ParticleSample value frame holds one target at the origin.
    The matching gas view has a generator there at 10000 K.

    >>> from pynbodyext.properties import particle_trajectories, trajectory_environment
    >>> tracks = particle_trajectories({1: frame})
    >>> env = trajectory_environment(tracks, {1: gas}, method="nearest")
    >>> assert float(env.distance[0, 0]) == 0
    >>> assert float(env.fields["temp"][0, 0]) == 10000
    """
    if method not in ("sph", "nearest", "grid"):
        raise ValueError("Choose sph, nearest or grid.")
    if method == "grid" and box_size is not None:
        raise ValueError("Grid samples use the periodicity of the supplied product.")
    validate_tracks(tracks)
    targets = _targets(fields)
    shape = tracks.present.shape
    output = {
        key: SimArray(np.full((*shape, 3) if key == "vel" else shape, np.nan), unit) for key, unit in targets.items()
    }
    coverage = np.zeros(shape)
    reasons = np.full(shape, "absent", dtype=object)
    distance = SimArray(np.full(shape, np.nan), "kpc") if method == "nearest" else None
    ids = np.full(shape, None, dtype=object) if method == "nearest" else None
    for i, snap in enumerate(tracks.snapshots):
        rows = np.flatnonzero(tracks.present[i])
        if tracks.reasons[i] is not None:
            reasons[i] = tracks.reasons[i]
            continue
        if not len(rows):
            continue
        source = snapshots(snap) if callable(snapshots) else snapshots.get(snap)
        if source is None:
            reasons[i, rows] = "missing_snapshot"
            continue
        points = np.asarray(tracks.position[i, rows].in_units("kpc"), dtype=float)
        size = box_size[snap] if isinstance(box_size, Mapping) else box_size
        samples = _sample_frame(source, points, targets, method, size, smooth_field, id_field)
        del source
        if samples is None:
            reasons[i, rows] = "empty"
            continue
        if ids is not None and distance is not None:
            distance[i, rows] = samples.distance
            ids[i, rows] = samples.ids
        count = np.zeros(len(rows), dtype=int)
        for name, data in samples.fields.items():
            if data.shape != (len(rows), *output[name].shape[2:]):
                raise ValueError(f"Unexpected field shape for {name}.")
            if name in ("rho", "temp") and np.any(data < 0):
                raise ValueError(f"{name} must be nonnegative.")
            count += np.isfinite(data).reshape(len(rows), -1).all(axis=1)
            output[name][i, rows] = data
        complete = count == len(targets)
        reasons[i, rows] = np.where(count, "partial", "no_support")
        reasons[i, rows[complete]] = None
        coverage[i, rows] = np.where(complete, samples.coverage, 0)
    relative, pressure = _relative_motion(tracks.velocity, output)
    return TrajectoryEnvironment(
        tracks.snapshots,
        tracks.ids,
        tracks.id_field,
        tracks.refs,
        tracks.present.copy(),
        method,
        output,
        SimArray(coverage, "1"),
        tuple(map(tuple, reasons)),
        relative,
        pressure,
        distance,
        tuple(map(tuple, ids)) if ids is not None else None,
    )


def phase_residence(
    environment: TrajectoryEnvironment,
    *,
    times_gyr: Mapping[int, float],
    temperature_cuts: Any = (1e4, 1e5, 1e6),
    max_snapshot_gap: int | None = 1,
    pressure_threshold: Any = None,
) -> dict[str, Any]:
    """Estimate residence and pressure exposure on observed adjacent intervals.

    Parameters
    ----------
    environment : TrajectoryEnvironment
        Sampled temperatures and pressures along trajectories.
    times_gyr : mapping
        Snapshot numbers mapped to cosmic times.
    temperature_cuts : array-like, optional
        Increasing phase boundaries in K.
    max_snapshot_gap : int or None, optional
        Largest allowed step in output number.
    pressure_threshold : scalar, optional
        Pressure cut in dyn/cm² for exposure time.

    Returns
    -------
    dict
        Residence times in Gyr, phase transitions and pressure statistics per target.

    See Also
    --------
    trajectory_environment : Sample gas around each target.

    Notes
    -----
    Each accepted interval adds Δt/2 to both endpoint bins. This quadrature cannot resolve short
    excursions.

    Times in Gyr must increase. Skip intervals where either endpoint is
    missing or the snapshot-number gap exceeds max_snapshot_gap. None allows
    arbitrary spacing between recorded frames. Assign half the interval to
    each endpoint's phase, with threshold ties on the hotter side. Count
    changes only between observed endpoint phases. Do not infer intermediate
    phases. Residence is ordered by query then phase, transition counts by
    query, earlier phase, later phase. Missing samples have phase -1.

    Pressure uses its own valid intervals. Its trapezoidal integral is NaN
    with no observed time. Optional time at or above pressure_threshold
    (bare dyn/cm²) uses the same half-interval convention as residence.

    Examples
    --------
    Use a gas snapshot named gas with two particles on the x axis at
    0 and 1 kpc. Their masses are 1 and 2 Msol, temperatures 10000 K,
    densities equal, x velocities +3 and -3 km/s and IDs consecutive.

    Use a ParticleSample result frame for one target at the origin.

    >>> from pynbodyext.properties import particle_trajectories, trajectory_environment, phase_residence
    >>> tracks = particle_trajectories({1: frame, 2: frame})
    >>> env = trajectory_environment(tracks, {1: gas, 2: gas}, method="nearest")
    >>> phases = phase_residence(env, times_gyr={1: 0.0, 2: 1.0}, temperature_cuts=[10000.0])
    >>> assert float(phases["residence_time"][0, 1]) == 1
    """
    env = environment
    if "temp" not in env.fields:
        raise ValueError("Phase residence requires temperature samples (temp).")
    values = np.asarray(env.fields["temp"].in_units("K"))
    valid = np.isfinite(values)
    available = valid.any(axis=1)
    if env.ram_pressure is not None:
        available |= np.isfinite(np.asarray(env.ram_pressure)).any(axis=1)
    missing = tuple(None if a else "missing" for a in available)
    axis = snapshot_axis(env.snapshots, missing, env.refs, times_gyr, max_snapshot_gap)
    dt = np.diff(axis.times)[:, None]
    usable = np.array([reason is None for reason in axis.reasons[1:]], dtype=bool)[:, None]

    def weights(valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pairs = valid[:-1] & valid[1:] & usable
        w = np.zeros(valid.shape)
        half = np.where(pairs, dt / 2, 0)
        w[:-1] += half
        w[1:] += half
        return w, pairs

    cuts = _temperature_cuts(kelvin_cuts(temperature_cuts))
    nphase = len(cuts) + 1
    phase = np.where(valid, np.searchsorted(cuts, values, side="right"), -1)
    w, observed = weights(valid)
    residence = np.zeros((len(env.ids), nphase))
    transitions = np.zeros((len(env.ids), nphase, nphase), dtype=np.int64)
    t, j = np.nonzero(valid)
    np.add.at(residence, (j, phase[t, j]), w[t, j])
    t, j = np.nonzero(observed & (phase[:-1] != phase[1:]))
    np.add.at(transitions, (j, phase[t, j], phase[t + 1, j]), 1)
    report: dict[str, Any] = {
        "ids": env.ids,
        "snapshots": env.snapshots,
        "temperature_cuts": SimArray(cuts, "K"),
        "phase": phase,
        "residence_time": SimArray(residence, "Gyr"),
        "transitions": transitions,
        "observed_time": SimArray(w.sum(axis=0), "Gyr"),
        "interval_mask": observed,
    }
    if env.ram_pressure is not None:
        pressure = np.asarray(env.ram_pressure.in_units(_PRESSURE))
        w, observed = weights(np.isfinite(pressure))
        duration = w.sum(axis=0)
        integral = np.sum(w * np.where(w > 0, pressure, 0), axis=0)
        report["pressure_observed_time"] = SimArray(duration, "Gyr")
        report["pressure_interval_mask"] = observed
        report["ram_pressure_integral"] = SimArray(np.where(duration > 0, integral, np.nan), "dyn cm^-2 Gyr")
        if pressure_threshold is not None:
            threshold = quantity_value(pressure_threshold, _PRESSURE, "pressure_threshold")
            if threshold < 0:
                raise ValueError("pressure_threshold must be nonnegative.")
            report["above_threshold_time"] = SimArray(np.sum(w * (pressure >= threshold), axis=0), "Gyr")
    elif pressure_threshold is not None:
        raise ValueError("Pressure threshold requires rho and vel.")
    return report
