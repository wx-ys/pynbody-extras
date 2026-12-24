"""Follow measured targets in physical coordinates on a CameraTimeline."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any, Self

import numpy as np
from pynbody.array import SimArray

from pynbodyext.calculate.store import RecordRef
from pynbodyext.calculate.study.table import SavedResultRef, StudyTable, TimelineView
from pynbodyext.imaging.volume import Camera, CameraPath, CameraTimeline, VolumeSequence
from pynbodyext.imaging.volume._time import _gyr, _vector
from pynbodyext.util.arrays import scalar_in_units
from pynbodyext.util.camera import _coordinates

from .scenes import Scene, scene
from .storage import load

if TYPE_CHECKING:
    from pynbodyext.database.study import Study
    from pynbodyext.properties.histories.trajectories import ParticleTrajectories
    from pynbodyext.sublink import Key, SubLinkTree

__all__ = ["GalaxyTrack"]

_XYZ = tuple[float, float, float]


def _xyz(value: Any, name: str) -> _XYZ:
    xyz = _coordinates(value, "kpc")
    if xyz.shape != (3,):
        raise ValueError(f"{name} must be one xyz position.")
    return tuple(xyz.tolist())


@dataclass(frozen=True, slots=True)
class _Target:
    snapshot: int
    number: int
    center: _XYZ | None
    reason: str | None = None
    ref: SavedResultRef | None = None
    volume_ref: SavedResultRef | None = None


def _loader(source: Any, db: Any) -> Callable[[], Scene]:
    if isinstance(source, (SavedResultRef, RecordRef)) or hasattr(source, "output_path"):
        if db is None:
            raise ValueError("Supply db to load a pinned volume.")
        if isinstance(source, RecordRef) and source.version_id is None:
            raise ValueError("A stored volume requires a pinned version.")
        return lambda: scene(load(db, source))
    if callable(source):
        return lambda: scene(source())
    return partial(scene, source)


@dataclass(frozen=True, slots=True)
class GalaxyTrack:
    """A detached sequence of target positions with explicit snapshot identities.

    Attributes
    ----------
    _targets : tuple
        Snapshot identities, centres and gap reasons built by the factory.
    _times : tuple[float, ...]
        Time per target in Gyr, potentially NaN for gaps.
    boxsize : tuple of float or None
        Optional physical periods in kpc for segment-wise unwrapping.

    See Also
    --------
    observe_timeline : Measure scheduled snapshots along the track.

    Notes
    -----
    Use from_sublink, from_study or from_particles. All constructors take
    a snapshot-to-physical-time mapping (bare Gyr) and xyz centers in a
    common physical frame (bare kpc). A time may be omitted for a gap.
    Increasing snapshot numbers must correspond to increasing physical time.

    By default positions are used verbatim. An explicit, constant boxsize
    unwraps each uninterrupted segment using the shortest periodic step
    per axis. This assumes motion below half a period between measurements.
    Render these paths with matching periodic geometry or realign each
    scene to the unwrapped positions. Tracking never translates the data.

    Examples
    --------
    Use a SubLink tree whose root (99, 7) follows (97, 8) and (96, 7). Supply only
    the last centre to preserve earlier gaps.

    >>> from pynbodyext import viz
    >>> t = viz.GalaxyTrack.from_sublink(tree, (99, 7), centers={(99, 7): (1, 2, 3)}, times={99: 1.0})
    >>> assert t.snapshots == (96, 97, 99) and len(t.segments()[0]) == 1
    """

    _targets: tuple[_Target, ...]
    _times: tuple[float, ...]
    boxsize: _XYZ | None

    @classmethod
    def _build(cls, targets: Iterable[_Target], times: Mapping[int, Any], boxsize: Any) -> Self:
        if not isinstance(times, Mapping):
            raise TypeError("Supply a mapping of snapshot numbers to physical times.")
        period = None
        if boxsize is not None:
            lengths = _coordinates(boxsize, "kpc")
            if lengths.ndim == 0:
                lengths = np.repeat(lengths, 3)
            if lengths.shape != (3,) or np.any(lengths <= 0):
                raise ValueError("boxsize must be a positive length or xyz triple.")
            period = tuple(lengths.tolist())
        ordered = tuple(sorted(targets, key=lambda t: t.snapshot))
        previous = -np.inf
        epochs: list[float] = []
        for target in ordered:
            if target.snapshot not in times:
                if target.center is not None:
                    raise ValueError(f"Missing time for snapshot {target.snapshot}.")
                epochs.append(np.nan)
                continue
            time = scalar_in_units(_gyr(times[target.snapshot]), "Gyr", "time")
            if not previous < time < np.inf:
                raise ValueError("Snapshot times must be finite and strictly increasing.")
            previous = time
            epochs.append(time)
        return cls(ordered, tuple(epochs), period)

    @classmethod
    def from_sublink(
        cls,
        tree: SubLinkTree,
        root: Key,
        *,
        centers: Mapping[Key, Any] | Callable[[Key], Any],
        times: Mapping[int, Any],
        boxsize: Any = None,
    ) -> Self:
        """Follow FirstProgenitorID and join centers by (SnapNum, SubfindID).

        Supply a mapping or a callback taking this pair. Missing mapping
        entries and None results remain visible as gaps. A skipped snapshot
        number with no recorded node never creates a fictitious row.
        """
        lookup = centers.get if isinstance(centers, Mapping) else centers
        targets = []
        for node in tree.main_branch(root):
            point = lookup(node.key)
            if point is None:
                targets.append(_Target(*node.key, None, "missing_center"))
            else:
                targets.append(_Target(*node.key, _xyz(point, "center")))
        return cls._build(targets, times, boxsize)

    @classmethod
    def from_study(
        cls,
        source: Study | StudyTable | TimelineView,
        center: str = "center",
        *,
        times: Mapping[int, Any],
        field: str | None = None,
        volume: str | None = None,
        boxsize: Any = None,
    ) -> Self:
        """Collect an existing branch Study or consume a detached table or timeline.

        A live Study is collected with missing="keep" and never run. Use
        a center measurement such as CenPos, or supply field to select one
        vector from a mapping. The optional volume column contributes only
        its pinned receipts to the returned track.
        """
        axis: TimelineView | None
        if isinstance(source, TimelineView):
            axis = source
        else:
            table = source if isinstance(source, StudyTable) else source.collect(missing="keep")
            axis = table.timeline
        if axis is None:
            raise ValueError("Tracking requires a Study with a branch timeline.")
        volumes = None if volume is None else axis._cells_for_label(volume)
        targets = []
        for key, cell in axis._cells_for_label(center).items():
            if not cell.has_value:
                targets.append(_Target(*key, None, cell.reason or cell.status))
                continue
            value = cell.value
            position = _xyz(value if field is None else value[field], "center")
            ref = volumes[key].ref if volumes is not None and volumes[key].has_value else None
            targets.append(_Target(*key, position, ref=cell.ref, volume_ref=ref))
        return cls._build(targets, times, boxsize)

    @classmethod
    def from_particles(
        cls, tracks: ParticleTrajectories, particle_id: int, *, times: Mapping[int, Any], boxsize: Any = None
    ) -> Self:
        """Follow a tracer by its exact integer ID in the observed frame.

        Repeated queries for the same ID use the first occurrence. A missing
        measurement and an absent tracer in a valid measurement are distinct.
        """
        if isinstance(particle_id, (bool, np.timedelta64)) or not isinstance(particle_id, (int, np.integer)):
            raise TypeError("particle_id must be an integer.")
        number = int(particle_id)
        try:
            row = tracks.ids.index(number)
        except ValueError as exc:
            raise KeyError(number) from exc
        targets = []
        for i, snap in enumerate(tracks.snapshots):
            reason = tracks.reasons[i]
            point = None
            if reason is None and tracks.present[i, row]:
                point = _xyz(tracks.position[i, row], "position")
            else:
                reason = reason or "particle_absent"
            targets.append(_Target(snap, number, point, reason, tracks.refs[i]))
        return cls._build(targets, times, boxsize)

    def __len__(self) -> int:
        return len(self._targets)

    @property
    def snapshots(self) -> tuple[int, ...]:
        """Return snapshot numbers in track order, including entries for gaps."""
        return tuple(t.snapshot for t in self._targets)

    @property
    def ids(self) -> tuple[int, ...]:
        """Snapshot-local SubfindIDs or the requested tracer ID."""
        return tuple(t.number for t in self._targets)

    @property
    def reasons(self) -> tuple[str | None, ...]:
        """None for each measured position and a reason for each gap."""
        return tuple(t.reason for t in self._targets)

    @property
    def refs(self) -> tuple[SavedResultRef | None, ...]:
        """Pinned center or particle sample receipts where available."""
        return tuple(t.ref for t in self._targets)

    @property
    def volume_refs(self) -> tuple[SavedResultRef | None, ...]:
        """Return each target's saved volume reference or None where no volume is linked."""
        return tuple(t.volume_ref for t in self._targets)

    @property
    def times(self) -> SimArray:
        """Detached physical times in Gyr, with NaN for untimed gaps."""
        return SimArray(self._times, "Gyr")

    @property
    def centers(self) -> SimArray:
        """Detached xyz positions in kpc, with a NaN row for each gap."""
        points = np.asarray([t.center or (np.nan,) * 3 for t in self._targets], dtype=float)
        if self.boxsize is not None:
            period = np.asarray(self.boxsize)
            for region in self._ranges():
                group = points[region]
                shifts = np.rint(np.diff(group, axis=0) / period)
                group[1:] -= np.cumsum(shifts, axis=0) * period
        return SimArray(points, "kpc")

    def _ranges(self, max_gap: int | None = None) -> Iterator[slice]:
        start = 0
        for i, target in enumerate(self._targets):
            gap = target.center is None
            if gap or (max_gap is not None and i > start and target.snapshot - self._targets[i - 1].snapshot > max_gap):
                if i > start:
                    yield slice(start, i)
                start = i + int(gap)
        if start < len(self):
            yield slice(start, len(self))

    def segments(self, *, max_snapshot_gap: int | None = None) -> tuple[Self, ...]:
        """Split at missing targets and optionally limit the snapshot number step."""
        if max_snapshot_gap is not None and (
            isinstance(max_snapshot_gap, (bool, np.timedelta64))
            or not isinstance(max_snapshot_gap, (int, np.integer))
            or max_snapshot_gap < 1
        ):
            raise ValueError("max_snapshot_gap must be a positive integer.")
        return tuple(type(self)(self._targets[s], self._times[s], self.boxsize) for s in self._ranges(max_snapshot_gap))

    def _require_complete(self) -> None:
        if any(t.center is None for t in self._targets):
            raise ValueError("This track has gaps. Select one of its segments() for a continuous shot.")

    def path(
        self,
        camera: Camera,
        *,
        times: Iterable[Any] | None = None,
        frames: int | None = None,
        offset: Any = None,
        look_at: bool = False,
        easing: str = "linear",
    ) -> CameraPath:
        """Place the target at mid-depth, preserving camera attitude by default.

        An explicit xyz offset places the slab center or observer relative
        to the target. With look_at=True, aim at the target from that offset.
        Additional output times or a uniform frame count interpolate
        camera poses only.
        """
        self._require_complete()
        if not isinstance(camera, Camera) or not isinstance(look_at, bool):
            raise TypeError("Supply a Camera and a Boolean look_at setting.")
        positions = np.asarray(self.centers)
        if offset is None:
            distance = 0.0 if camera.projection == "orthographic" else camera.near + camera.depth / 2
            shift = -distance * camera.normal
        else:
            shift = np.asarray(_xyz(offset, "offset"))
        observers = positions + shift
        if look_at:
            views = CameraPath.look_at(camera, observers, positions)
        else:
            recipe = camera.to_dict()
            views = CameraPath(Camera.from_dict({**recipe, "center": xyz.tolist()}) for xyz in observers)
        return CameraPath.keyframes(
            zip(self._times, views, strict=True),
            times=times,
            frames=frames,
            easing=easing,
            targets=positions if look_at else None,
        )

    def timeline(
        self,
        camera: Camera,
        sources: Mapping[int, Any] | None = None,
        *,
        db: Any = None,
        times: Iterable[Any] | None = None,
        dissolve_frames: int | None = None,
        offset: Any = None,
        look_at: bool = False,
        easing: str = "linear",
    ) -> CameraTimeline:
        """Bind a follow shot to snapshot-indexed volumes, scenes or zero-argument loaders.

        Supply db for pinned references and discovery hits. Omit sources
        to read pinned Study volumes. Scene loading is deferred until the
        resulting timeline is rendered or observed. Intermediate frames
        are display blends and cannot be used as exact observations.
        """
        self._require_complete()
        loaders = []
        if sources is None and db is None:
            raise ValueError("Supply snapshot sources or a db for the Study volume references.")
        for target in self._targets:
            snap = target.snapshot
            source = target.volume_ref if sources is None else sources.get(snap)
            if source is None:
                raise ValueError(f"Missing volume for snapshot {snap}.")
            loaders.append(_loader(source, db))
        series = VolumeSequence.from_times(self.times, loaders)
        samples = None if times is None else tuple(_vector(times))
        path = self.path(camera, times=samples, frames=dissolve_frames, offset=offset, look_at=look_at, easing=easing)
        return series.timeline(path, times=samples, dissolve_frames=dissolve_frames)
