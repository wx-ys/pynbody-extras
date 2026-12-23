"""Particle tracks and observed crossings of a spherical aperture."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from pynbody import units
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap

from pynbodyext.calculate import Param, PropertyBase
from pynbodyext.calculate.params.fields import record_init_value
from pynbodyext.calculate.study.table import SavedResultRef, StudyTable
from pynbodyext.util._integers import is_integer
from pynbodyext.util.arrays import _id_array, match_ids

__all__ = ["ParticleSample", "ParticleTrajectories", "RecyclingEvent", "particle_trajectories"]


@PropertyBase.dataclass
class ParticleSample(PropertyBase[dict[str, Any]]):
    """Sample particles in query order in the current frame.

    Apply centering, wrapping and rest-frame corrections before measurement.
    Supply pos, vel, the identifier and any extra fields in memory or on disk.
    To follow particles leaving an aperture, use the full gas family or a
    selection wide enough to cover their subsequent paths.

    Parameters
    ----------
    ids : sequence of integers
        Particle or tracer IDs in one stable namespace. Repeats are retained.
    id_field : str, default "iord"
        Field of unique integer IDs in the current selection.
    fields : mapping of str to str, optional
        Additional scalar fields mapped to physical units, for example
        {"mass": "Msol", "temp": "K"}.

    Returns
    -------
    dict
        Both calc(sim) and calc.run(sim).value give ids, id_field, a present
        mask per query, position in kpc and velocity in km/s of shape (N, 3),
        plus extra fields of length N. Missing rows have NaN values.

    See Also
    --------
    particle_trajectories : Join sampled frames by query.

    Notes
    -----
    Lookup matches IDs exactly. An absent ID in a restricted selection does not establish
    physical ejection. Matching IDs alone cannot establish gas ancestry.

    Examples
    --------
    Use a gas snapshot named gas with two particles on the x axis at
    0 and 1 kpc. Their masses are 1 and 2 Msol, temperatures 10000 K,
    densities equal, x velocities +3 and -3 km/s and IDs consecutive.

    The first gas ID is 2**63 + 1.

    >>> from pynbodyext.properties import ParticleSample
    >>> sample = ParticleSample([2**63 + 1, 42])(gas)
    >>> assert sample["present"].tolist() == [True, False]
    """

    signature_name = "pynbodyext.properties.ParticleSample"

    ids: ArrayLike
    id_field: str = Param.static(default="iord", kw_only=True)
    fields: Mapping[str, str] | None = Param.static(default=None, kw_only=True)

    def __post_init__(self) -> None:
        # Freeze exact Python integers. A mixed signed/unsigned NumPy array
        # could round IDs, and a long array alone only gives a hash for replay.
        self.ids = tuple(map(int, _id_array(self.ids, "ids")))
        record_init_value(self, "ids", self.ids)
        if not isinstance(self.id_field, str) or not self.id_field:
            raise ValueError("id_field must name an integer field.")
        if self.fields is not None:
            if not isinstance(self.fields, Mapping) or not all(
                isinstance(k, str) and k and k != self.id_field and isinstance(v, str) and v
                for k, v in self.fields.items()
            ):
                raise ValueError("fields must map additional scalar field names to physical units.")
            self.fields = dict(self.fields)
            record_init_value(self, "fields", self.fields)

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, Any]:
        """Match particle IDs in query order and return positions, velocities, extra fields and a presence mask."""
        with sim.lazy_derive_off:
            source, rows = match_ids(sim[params.id_field], params.ids)
        present = np.zeros(len(params.ids), dtype=bool)
        present[rows] = True
        context = sim.conversion_context()

        def sample(name: str, target: str, shape: tuple[int, ...] = ()) -> SimArray:
            with sim.lazy_derive_off:
                field = sim[name]
            raw = np.asarray(field)
            if raw.shape != (len(sim), *shape) or raw.dtype.kind not in "iuf":
                raise ValueError(f"Expected a real {'vector' if shape else 'scalar'} per particle in {name!r}.")
            selected = raw[source].astype(float, copy=False)
            if target != "1" or units.has_unit(field):
                selected *= field.units.ratio(target, **context)
            if not np.isfinite(selected).all():
                raise ValueError(f"Sampled {name!r} must be finite.")
            values = np.full((len(present), *shape), np.nan)
            values[rows] = selected
            return SimArray(values, target)

        return {
            "ids": params.ids,
            "id_field": params.id_field,
            "present": present,
            "position": sample("pos", "kpc", (3,)),
            "velocity": sample("vel", "km s^-1", (3,)),
            "fields": {key: sample(key, unit) for key, unit in (params.fields or {}).items()},
        }


@dataclass(frozen=True, slots=True)
class RecyclingEvent:
    """One observed inside-to-outside crossing and its possible return.

    Attributes
    ----------
    particle_id : int
        Tracked identifier.
    query_index : int
        Zero-based query row.
    ejection : tuple of int
        Output numbers bracketing the outward transition.
    return_interval : tuple or None
        Output numbers around re-entry, absent for an open cycle.
    duration_bounds_gyr : tuple or None
        Time outside bounded in Gyr for a closed cycle with a clock.
    reason : str or None
        Interruption or missing return status, absent for a closed cycle.

    See Also
    --------
    ParticleTrajectories.recycling_events : Find cycles in a spherical aperture.

    Notes
    -----
    For ejection times bounded by a and b and return times by c and d, the duration ranges from
    c − b to d − a.

    Crossing intervals are snapshot pairs. A completed cycle has no reason.
    Otherwise the reason identifies a coverage break or the end of the series.

    Examples
    --------
    Use a ParticleTrajectories instance track. Its first query has radii
    2, 10, 11, 4, 3 kpc at snapshots 1 through 5, with cosmic times in times.

    >>> from pynbodyext.properties import RecyclingEvent
    >>> event = track.recycling_events(10, times_gyr=times)[0]
    >>> assert isinstance(event, RecyclingEvent)
    >>> assert event.ejection == (1, 2) and event.return_interval == (3, 4)
    """

    particle_id: int
    query_index: int
    ejection: tuple[int, int]
    return_interval: tuple[int, int] | None
    duration_bounds_gyr: tuple[float, float] | None
    reason: str | None


@dataclass(frozen=True, slots=True, eq=False)
class ParticleTrajectories:
    """Detached tracks ordered by snapshot, query row, then vector component.

    Attributes
    ----------
    snapshots : tuple of int
        Increasing snapshot numbers.
    ids : tuple of int
        Particle identifiers in original query order, including repetitions.
    id_field : str
        Name of the identifier column.
    present : ndarray
        Presence by snapshot and query.
    position : SimArray
        Cartesian coordinates in kpc with final dimension three.
    velocity : SimArray
        Cartesian velocities in km/s with final dimension three.
    fields : dict
        Additional scalar arrays with their requested physical units.
    reasons : tuple
        Missing-frame status or None per snapshot.
    refs : tuple
        Saved result reference or None per snapshot.

    See Also
    --------
    particle_trajectories : Combine ParticleSample results into ordered tracks.
    first_infall : Estimate nested aperture entry times.

    Notes
    -----
    A missing query can reflect selection boundaries or unavailable particles. Use the mask and
    frame status together before inferring a trajectory break.

    Frame reasons and pinned refs follow the snapshot axis. The two-dimensional
    present mask also records losses of individual particles in valid frames.

    Examples
    --------
    Use a ParticleSample result frame for one present object.

    >>> from pynbodyext.properties import particle_trajectories
    >>> tracks = particle_trajectories({4: frame, 3: None})
    >>> assert tracks.snapshots == (3, 4) and tracks.reasons == ("missing", None)
    """

    snapshots: tuple[int, ...]
    ids: tuple[int, ...]
    id_field: str
    present: np.ndarray
    position: SimArray
    velocity: SimArray
    fields: dict[str, SimArray]
    reasons: tuple[str | None, ...]
    refs: tuple[SavedResultRef | None, ...]

    def _coordinates(self, values: Mapping[int, float] | float, name: str) -> np.ndarray:
        coordinates = np.full(len(self.snapshots), np.nan)
        for i, snap in enumerate(self.snapshots):
            if isinstance(values, Mapping):
                if snap not in values:
                    if self.reasons[i] is not None:
                        continue
                    raise ValueError(f"{name} missing for snapshot {snap}.")
                value = values[snap]
            else:
                value = values
            if not np.isscalar(value) or np.asarray(value).dtype.kind not in "iuf" or not np.isfinite(value):
                raise ValueError(f"{name} requires finite real numbers.")
            coordinates[i] = value
        return coordinates

    def recycling_events(
        self,
        radius_kpc: float | Mapping[int, float],
        *,
        times_gyr: Mapping[int, float] | None = None,
        max_snapshot_gap: int | None = 1,
    ) -> tuple[RecyclingEvent, ...]:
        """Find outward crossings and subsequent returns in each query row.

        Parameters
        ----------
        radius_kpc : float or mapping
            Positive physical radius in kpc or a radius by snapshot.
        times_gyr : mapping, optional
            Cosmic times in Gyr by snapshot for duration bounds.
        max_snapshot_gap : int or None, optional
            Largest allowed increment between successive output numbers.

        Returns
        -------
        tuple of RecyclingEvent
            Observed ejections by query then time. Each includes a return
            bracket or a reason why the cycle could not be closed.

        See Also
        --------
        first_infall : Measure the first inward transitions at two radii.

        Notes
        -----
        Distances are measured from the coordinate origin in each frame.
        Center all measurements on the same physical system before sampling.

        Radius can be constant or supplied by snapshot. A position on the
        boundary is outside. Moving the boundary can itself cause a crossing.
        Missing frames and absent particles break continuity. Times and radii
        may be omitted for frames without a sample. By default only
        consecutive snapshot numbers are compared. Set max_snapshot_gap to
        None to compare all adjacent recorded outputs regardless of spacing.

        Supply increasing physical times by snapshot for lower and upper
        bounds on the time outside, assuming one crossing per transition
        interval. No interpolation is performed. At the last output, an
        open cycle is marked "not_returned".

        Examples
        --------
        Use a ParticleTrajectories instance track whose first query has radii
        2, 10, 11, 4, 3 kpc at snapshots 1 through 5, with cosmic times in times.

        >>> import numpy as np
        >>> event = track.recycling_events(10, times_gyr=times)[0]
        >>> bounds = (times[3] - times[2], times[4] - times[1])
        >>> assert np.allclose(event.duration_bounds_gyr, bounds)
        """
        radii = self._coordinates(radius_kpc, "radius_kpc")
        if np.any(radii <= 0):
            raise ValueError("radius_kpc must be positive.")
        times = None
        if times_gyr is not None:
            times = self._coordinates(times_gyr, "times_gyr")
            if np.any(np.diff(times[np.isfinite(times)]) <= 0):
                raise ValueError("times_gyr must be strictly increasing.")
        if max_snapshot_gap is not None and not is_integer(max_snapshot_gap, 1):
            raise ValueError("max_snapshot_gap must be a positive integer or None.")

        snaps = self.snapshots
        distance_kpc = np.hypot.reduce(np.asarray(self.position), axis=-1) * self.position.units.ratio("kpc")
        inside = distance_kpc < radii[:, None]
        events = []
        for row, particle_id in enumerate(self.ids):
            start = None
            for i in range(1, len(snaps) + 1):
                reason = None
                if i == len(snaps):
                    reason = "not_returned"
                elif not (self.present[i - 1, row] and self.present[i, row]):
                    reason = self.reasons[i] or self.reasons[i - 1] or "particle_missing"
                elif max_snapshot_gap is not None and snaps[i] - snaps[i - 1] > max_snapshot_gap:
                    reason = "snapshot_gap"
                elif inside[i - 1, row] == inside[i, row]:
                    continue
                elif inside[i - 1, row]:
                    start = i
                    continue
                if start is None:
                    continue
                ejection = (snaps[start - 1], snaps[start])
                returned = (snaps[i - 1], snaps[i]) if reason is None else None
                bounds = None
                if returned is not None and times is not None:
                    bounds = (float(times[i - 1] - times[start]), float(times[i] - times[start - 1]))
                events.append(RecyclingEvent(particle_id, row, ejection, returned, bounds, reason))
                start = None
        return tuple(events)


def _collect_frames(
    source: StudyTable | Mapping[int, dict[str, Any] | None], label: str | None
) -> tuple[dict[int, dict[str, Any]], dict[int, str], dict[int, SavedResultRef | None]]:
    reasons: dict[int, str] = {}
    refs: dict[int, SavedResultRef | None] = {}
    frames: dict[int, dict[str, Any]] = {}
    if isinstance(source, StudyTable):
        axis = source.timeline
        if axis is None or label is None:
            raise ValueError("A StudyTable requires a branch timeline and column label.")
        for (snap, _), cell in axis._cells_for_label(label).items():
            if cell.has_value:
                frames[snap] = cell.value
                refs[snap] = cell.ref
            else:
                reasons[snap] = cell.reason or cell.status
    else:
        if label is not None or not isinstance(source, Mapping):
            raise ValueError("Provide a snapshot mapping without a column label.")
        for snap, frame in source.items():
            if not is_integer(snap, 0):
                raise ValueError("Snapshot numbers must be nonnegative integers.")
            if frame is None:
                reasons[int(snap)] = "missing"
            else:
                frames[int(snap)] = frame
    if not frames:
        raise ValueError("At least one sample is required to construct trajectories.")
    required = {"ids", "id_field", "present", "position", "velocity", "fields"}
    for snap, frame in frames.items():
        if (
            not isinstance(frame, dict)
            or set(frame) != required
            or not isinstance(frame["id_field"], str)
            or not frame["id_field"]
            or not isinstance(frame["fields"], dict)
            or not all(isinstance(v, SimArray) for v in frame["fields"].values())
        ):
            raise ValueError(f"Expected a ParticleSample value at snapshot {snap}.")
    return frames, reasons, refs


def particle_trajectories(
    source: StudyTable | Mapping[int, dict[str, Any] | None], label: str | None = None
) -> ParticleTrajectories:
    """Stack ParticleSample results in increasing snapshot order.

    Parameters
    ----------
    source : StudyTable or mapping
        Branch or snapshot numbers mapped to ParticleSample outputs and explicit gaps.
    label : str, optional
        ParticleSample column for table input. Omit for a mapping.

    Returns
    -------
    ParticleTrajectories
        Position in kpc and velocity in km/s with shape (snapshots, queries, 3), presence mask,
        extra fields, reasons and receipts. Missing coordinates are NaN.

    See Also
    --------
    trajectory_environment : Sample gas around the resulting tracks.

    Notes
    -----
    Stack on the snapshot axis without reordering query rows. Presence refers to the selected
    family and aperture at each epoch. An absent row alone cannot establish destruction or
    ejection.

    Pass a detached branch StudyTable and column label, or a snapshot-number
    mapping with None for known gaps. All frames must use the same ID namespace,
    query order, field set and reference-frame convention. At least one sample
    is needed to define the axes. No skipped snapshots are inserted.

    Examples
    --------
    The preloaded frame is a ParticleSample value for one present object.

    >>> from pynbodyext.properties import particle_trajectories
    >>> tracks = particle_trajectories({4: frame, 3: None})
    >>> assert tracks.position.shape == (2, 1, 3)
    >>> assert tracks.present[:, 0].tolist() == [False, True]
    """
    frames, reasons, refs = _collect_frames(source, label)
    snapshots = tuple(sorted(frames.keys() | reasons.keys()))
    first = frames[min(frames)]
    ids = tuple(map(int, _id_array(first["ids"], "ids")))
    id_field = first["id_field"]
    shape = (len(snapshots), len(ids))
    present = np.zeros(shape, dtype=bool)
    position = SimArray(np.full((*shape, 3), np.nan), "kpc")
    velocity = SimArray(np.full((*shape, 3), np.nan), "km s^-1")
    fields = {name: SimArray(np.full(shape, np.nan), array.units) for name, array in first["fields"].items()}
    for i, snap in enumerate(snapshots):
        if snap not in frames:
            continue
        frame = frames[snap]
        if (
            frame["id_field"] != id_field
            or tuple(map(int, _id_array(frame["ids"], "ids"))) != ids
            or frame["fields"].keys() != fields.keys()
        ):
            raise ValueError(f"Inconsistent ParticleSample IDs or fields at snapshot {snap}.")
        mask = np.asarray(frame["present"])
        if mask.shape != (len(ids),) or mask.dtype.kind != "b":
            raise ValueError(f"Invalid particle presence mask at snapshot {snap}.")
        present[i] = mask
        pairs = [(position, frame["position"]), (velocity, frame["velocity"])]
        pairs.extend((array, frame["fields"][key]) for key, array in fields.items())
        for output, value in pairs:
            if not isinstance(value, SimArray) or value.shape != output.shape[1:] or value.dtype.kind not in "iuf":
                raise ValueError(f"Invalid particle measurement at snapshot {snap}.")
            observed = np.asarray(value)[mask] * value.units.ratio(output.units)
            if not np.isfinite(observed).all():
                raise ValueError(f"Particle measurements must be finite at snapshot {snap}.")
            np.asarray(output)[i, mask] = observed
    return ParticleTrajectories(
        snapshots,
        ids,
        id_field,
        present,
        position,
        velocity,
        fields,
        tuple(reasons.get(s) for s in snapshots),
        tuple(refs.get(s) for s in snapshots),
    )
