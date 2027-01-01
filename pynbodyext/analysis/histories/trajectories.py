"""Particle tracks and observed crossings of a spherical aperture."""

from collections.abc import Mapping
from dataclasses import dataclass
from itertools import pairwise
from typing import Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.calculate.study.table import SavedResultRef, StudyTable
from pynbodyext.util._integers import is_integer
from pynbodyext.util.arrays import integer_ids, scaled_values

from .timeline import clock_gyr, coverage_breaks, lengths_kpc, timeline_values

__all__ = ["ParticleTrajectories", "RecyclingEvent", "particle_trajectories"]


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
    velocity : SimArray or None
        Cartesian velocities in km/s with final dimension three, or None
        for a position-only sample.
    fields : dict
        Additional scalar arrays with their requested physical units.
    single_scales : tuple of dict
        Per-snapshot multipliers from original float32 units to each stored
        field's unit. Older tracks can omit this precision information.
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
    velocity: SimArray | None
    fields: dict[str, SimArray]
    reasons: tuple[str | None, ...]
    refs: tuple[SavedResultRef | None, ...]
    single_scales: tuple[dict[str, float], ...] = ()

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
        validate_tracks(self)
        snaps = self.snapshots
        distance, radii = aperture_distances(self, radius_kpc)
        times = None if times_gyr is None else clock_gyr(snaps, self.reasons, times_gyr)
        breaks = coverage_breaks(snaps, self.reasons, max_snapshot_gap)
        inside = distance < radii[:, None]
        events = []
        for row, particle_id in enumerate(self.ids):
            start = None
            for i in range(1, len(snaps) + 1):
                reason = None
                if i == len(snaps):
                    reason = "not_returned"
                elif not (self.present[i - 1, row] and self.present[i, row]):
                    reason = self.reasons[i] or self.reasons[i - 1] or "particle_missing"
                elif breaks[i] is not None:
                    reason = breaks[i]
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


def validate_tracks(t: ParticleTrajectories, *, unique: bool = False, require_mass: bool = False) -> np.ndarray:
    """Validate detachable axes and coverage before indexing, returning exact query IDs.

    Query rows may repeat. Estimators that sum a physical cohort must require
    uniqueness. Measured values are checked by the methods that consume them.
    """
    if not isinstance(t.id_field, str) or not t.id_field:
        raise ValueError("Supply the trajectory id_field.")
    ids = integer_ids(t.ids, "ids", unique=unique)
    if (
        not isinstance(t.snapshots, (tuple, list))
        or not t.snapshots
        or any(not is_integer(s, 0) for s in t.snapshots)
        or any(int(a) >= int(b) for a, b in pairwise(t.snapshots))
    ):
        raise ValueError("Trajectory snapshot numbers must be strictly increasing nonnegative integers.")
    shape = (len(t.snapshots), len(ids))
    if (
        any(not isinstance(items, (tuple, list)) or len(items) != shape[0] for items in (t.reasons, t.refs))
        or any(reason is not None and not isinstance(reason, str) for reason in t.reasons)
        or any(ref is not None and not isinstance(ref, SavedResultRef) for ref in t.refs)
    ):
        raise ValueError("Supply one frame status and reference per trajectory snapshot.")
    if (
        not isinstance(t.present, np.ndarray)
        or t.present.shape != shape
        or t.present.dtype.kind != "b"
        or np.ma.is_masked(t.present)
    ):
        raise ValueError("Supply a boolean presence mask without missing values aligned with snapshots and IDs.")
    for i, reason in enumerate(t.reasons):
        if reason is not None and t.present[i].any():
            raise ValueError("A missing snapshot cannot contain present particles.")
    if not isinstance(t.fields, Mapping) or (require_mass and "mass" not in t.fields):
        raise ValueError("Supply a mapping of sampled fields including mass when required.")

    def check_array(name: str, data: Any, expected: tuple[int, ...]) -> None:
        if (
            not isinstance(data, np.ndarray)
            or data.shape != expected
            or data.dtype.kind not in "iuf"
            or np.ma.is_masked(data)
        ):
            raise ValueError(f"Expected unmasked real {name} samples with shape {expected}.")

    if t.single_scales:
        if len(t.single_scales) != shape[0]:
            raise ValueError("Expected one precision mapping per snapshot.")
        for scales in t.single_scales:
            _check_scales(scales, t.fields)
    for field, data in t.fields.items():
        check_array(field, data, shape)
    check_array("position", t.position, (*shape, 3))
    if t.velocity is not None:
        check_array("velocity", t.velocity, (*shape, 3))
    return ids


def aperture_distances(
    tracks: ParticleTrajectories, radius_kpc: float | Mapping[int, float]
) -> tuple[np.ndarray, np.ndarray]:
    """Compare in native position units to keep a point on a converted boundary outside."""
    radii = lengths_kpc(tracks.snapshots, tracks.reasons, radius_kpc, "radius_kpc")
    radii *= units.kpc.ratio(tracks.position.units)
    distance = np.hypot.reduce(np.asarray(tracks.position, dtype=float), axis=-1)
    if not np.isfinite(distance[tracks.present]).all():
        raise ValueError("Observed distances must be finite.")
    return distance, radii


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
        Velocity is None if all sampled frames omit velocities.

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
    query order, field set, velocity option and reference frame. At least one sample
    is needed to define the axes. No skipped snapshots are inserted.

    Examples
    --------
    The preloaded frame is a ParticleSample value for one present object.

    >>> from pynbodyext.properties import particle_trajectories
    >>> tracks = particle_trajectories({4: frame, 3: None})
    >>> assert tracks.position.shape == (2, 1, 3)
    >>> assert tracks.present[:, 0].tolist() == [False, True]
    """
    return assemble_tracks(*timeline_values(source, label))


def _check_scales(scales: Mapping[str, float], fields: Mapping[str, SimArray]) -> None:
    if (
        not isinstance(scales, Mapping)
        or scales.keys() - fields.keys()
        or any(
            isinstance(scale, bool) or not isinstance(scale, (int, float)) or not np.isfinite(scale) or scale <= 0
            for scale in scales.values()
        )
    ):
        raise ValueError("Invalid float32 field conversion scales.")


def assemble_tracks(
    frames: Mapping[int, dict[str, Any]], reasons: Mapping[int, str], refs: Mapping[int, SavedResultRef | None]
) -> ParticleTrajectories:
    """Stack one projection of the input, sharing it with callers that inspect the first frame."""
    required = {"ids", "id_field", "present", "position", "velocity", "fields"}
    for snap, frame in frames.items():
        if (
            not isinstance(frame, dict)
            or set(frame) - {"single_scales"} != required
            or not isinstance(frame["id_field"], str)
            or not frame["id_field"]
            or not isinstance(frame["fields"], dict)
            or not all(isinstance(v, SimArray) for v in frame["fields"].values())
        ):
            raise ValueError(f"Expected a ParticleSample value at snapshot {snap}.")
    snapshots = tuple(sorted(frames.keys() | reasons.keys()))
    first = frames[min(frames)]
    ids = tuple(map(int, integer_ids(first["ids"], "ids")))
    id_field = first["id_field"]
    shape = (len(snapshots), len(ids))
    present = np.zeros(shape, dtype=bool)
    position = SimArray(np.full((*shape, 3), np.nan), "kpc")
    velocity = None if first["velocity"] is None else SimArray(np.full((*shape, 3), np.nan), "km s^-1")
    fields = {name: SimArray(np.full(shape, np.nan), array.units) for name, array in first["fields"].items()}
    scales: list[dict[str, float]] = [{} for _ in snapshots]
    for i, snap in enumerate(snapshots):
        if snap not in frames:
            continue
        frame = frames[snap]
        if (
            frame["id_field"] != id_field
            or (frame is not first and tuple(map(int, integer_ids(frame["ids"], "ids"))) != ids)
            or frame["fields"].keys() != fields.keys()
        ):
            raise ValueError(f"Inconsistent ParticleSample IDs or fields at snapshot {snap}.")
        mask = np.asarray(frame["present"])
        if np.ma.is_masked(frame["present"]) or mask.shape != (len(ids),) or mask.dtype.kind != "b":
            raise ValueError(f"Invalid particle presence mask at snapshot {snap}.")
        present[i] = mask
        if (frame["velocity"] is None) != (velocity is None):
            raise ValueError(f"Inconsistent particle velocity sampling at snapshot {snap}.")
        pairs = [(position, frame["position"])]
        if velocity is not None:
            pairs.append((velocity, frame["velocity"]))
        original = frame.get("single_scales", {})
        _check_scales(original, fields)
        for key, array in fields.items():
            column = frame["fields"][key]
            if isinstance(column, SimArray) and (column.dtype == np.float32 or key in original):
                scales[i][key] = original.get(key, 1.0) * float(column.units.ratio(array.units))
            pairs.append((array, column))
        for output, value in pairs:
            if not isinstance(value, SimArray) or value.shape != output.shape[1:] or value.dtype.kind not in "iuf":
                raise ValueError(f"Invalid particle measurement at snapshot {snap}.")
            observed = scaled_values(np.asarray(value)[mask], value.units.ratio(output.units))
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
        tuple(scales),
    )
