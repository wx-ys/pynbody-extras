"""Synchronize camera poses with physical snapshot times and blend linear images."""

from bisect import bisect_left
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from math import isfinite, ulp
from typing import Any, ClassVar, Self

import numpy as np
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.util.arrays import scalar_in_units
from pynbodyext.util.camera import Camera

from .animation import CameraPath, Renderable
from .render import RenderResult
from .transfer import TransferFunction

__all__ = ["CameraSample", "CameraTimeline", "EvolutionFrame", "VolumeSequence"]

_Source = Renderable | Callable[[], Renderable]
_Tick = tuple[float, int, int, float]


@dataclass(frozen=True, slots=True, eq=False)
class CameraSample:
    """One view, its physical time in Gyr and the contributing snapshot indices.

    The right snapshot has weight `fraction`. At an exact snapshot the two
    indices coincide. Planning a sample requires only times and camera poses.
    """

    camera: Camera
    time: SimArray
    source_indices: tuple[int, int]
    fraction: float

    @property
    def is_snapshot(self) -> bool:
        """Whether this sample coincides with a snapshot time."""
        return self.source_indices[0] == self.source_indices[1]


_Transfer = TransferFunction | Callable[[CameraSample], TransferFunction]


@dataclass(frozen=True, slots=True, eq=False)
class EvolutionFrame(RenderResult):
    """A volume frame at a physical time, with the provenance of its pixels.

    `time` is a scalar in Gyr. At a snapshot, both zero-based source
    indices coincide and `fraction` is zero. Between snapshots the right
    source has weight `fraction`. RGB, transmittance and coverage are all
    display blends in that case and cannot be used as physical predictions.
    """

    time: SimArray
    source_indices: tuple[int, int]
    fraction: float

    _viz_kind: ClassVar[str] = "evolution_frame_v1"

    def to_dict(self) -> dict[str, Any]:
        """Retain display blends and the snapshot coordinates that generated them."""
        return {
            **RenderResult.to_dict(self),
            "time": self.time,
            "source_indices": self.source_indices,
            "fraction": self.fraction,
        }

    @property
    def is_snapshot(self) -> bool:
        """Whether the frame comes directly from a single snapshot."""
        return self.source_indices[0] == self.source_indices[1]


def _gyr(value: Any) -> Any:
    """Promote SimArray times before conversion, while the unit is still available."""
    if np.ma.isMaskedArray(value):
        raise ValueError("Times cannot be masked.")
    if isinstance(value, SimArray) and units.has_unit(value):
        if value.dtype.kind not in "iuf":
            raise ValueError("Supply real-valued times.")
        # A float32 conversion can move exact endpoints outside the schedule.
        return np.asarray(value.astype(float, copy=False).in_units("Gyr"))
    return value


def _vector(times: Iterable[Any]) -> Iterable[Any]:
    if isinstance(times, (str, bytes)) or (isinstance(times, np.ndarray) and times.ndim != 1):
        raise ValueError("Supply a one-dimensional time vector.")
    return _gyr(times)


def _bracket(times: tuple[float, ...], time: float, tolerance: float | None = None) -> _Tick:
    right = bisect_left(times, time)
    left = max(0, right - 1)
    nearest = min((left, min(right, len(times) - 1)), key=lambda i: abs(times[i] - time))
    if tolerance is None:
        # Explicit times can differ by a few ULPs after unit conversion.
        tolerance = 4 * max(ulp(times[nearest]), ulp(time))
    if 0 < right < len(times) and times[right] - times[left] <= 4 * tolerance:
        # At this scale even a midpoint could be mistaken for an endpoint.
        tolerance = 0.0
    if abs(times[nearest] - time) <= tolerance:
        return times[nearest], nearest, nearest, 0.0
    if right == 0 or right == len(times):
        raise ValueError("Output times must lie within the snapshot interval.")
    fraction = (time - times[left]) / (times[right] - times[left])
    if not 0 < fraction < 1:
        raise ValueError("The requested blend fraction is unresolved.")
    return time, left, right, fraction


def _explicit(times: tuple[float, ...], samples: Iterable[Any]) -> Iterator[_Tick]:
    previous = -np.inf
    for sample in _vector(samples):
        t = scalar_in_units(_gyr(sample), "Gyr", "time")
        if not isfinite(t):
            raise ValueError("Output times must be finite.")
        tick = _bracket(times, t)
        if tick[0] <= previous:
            raise ValueError("Output times must be strictly increasing.")
        previous = tick[0]
        yield tick


def _schedule(times: tuple[float, ...], count: int | None) -> Iterator[_Tick]:
    """Yield time, source indices and right weight without a dense timeline."""
    if count is None:
        for i, time in enumerate(times):
            yield time, i, i, 0.0
        return
    start, stop = times[0], times[-1]
    intervals = count - 1
    spacing = (stop - start) / intervals
    if not 0 < spacing < np.inf:
        raise ValueError("The requested time grid is unresolved.")
    # Grid arithmetic is limited by the endpoint precision, including when
    # a relative-time sequence crosses zero. Never snap two ticks to one epoch.
    tolerance = min(4 * max(ulp(start), ulp(stop)), spacing / 4)
    previous = -np.inf
    for k in range(intervals + 1):
        time = stop if k == intervals else start + (stop - start) * (k / intervals)
        if k < intervals and time >= stop:
            raise ValueError("The requested time grid is unresolved. Reduce dissolve_frames.")
        tick = _bracket(times, time, tolerance)
        if tick[0] <= previous:
            raise ValueError("The requested time grid is unresolved. Reduce dissolve_frames.")
        previous = tick[0]
        yield tick


def _load(source: _Source) -> Renderable:
    scene = source() if callable(source) else source
    if not callable(getattr(scene, "render", None)):
        raise TypeError("Each loader must return a scene with a render method.")
    return scene


def _render(scene: Renderable, camera: Camera, transfer: TransferFunction, batch_size: int) -> RenderResult:
    frame = scene.render(camera, transfer, batch_size=batch_size)
    if not isinstance(frame, RenderResult):
        raise TypeError("The scene must return a RenderResult.")
    nx, ny = camera.resolution
    if (
        frame.camera is not camera
        or frame.rgb.shape != (ny, nx, 3)
        or frame.coverage.shape != (ny, nx)
        or frame.transmittance.shape != (ny, nx)
    ):
        raise ValueError("All scene results must use the supplied camera and resolution.")
    return frame


def _frame(a: RenderResult, b: RenderResult, sample: CameraSample, keep_images: bool) -> EvolutionFrame:
    def blend(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        # A caller may edit a native output while its source still participates
        # in the next blend. Keep the working images private.
        if sample.is_snapshot:
            return x.copy() if keep_images else x
        return (1 - sample.fraction) * x + sample.fraction * y

    return EvolutionFrame(
        a.camera,
        blend(a.rgb, b.rgb),
        blend(a.transmittance, b.transmittance),
        blend(a.coverage, b.coverage),
        sample.time.copy(),
        sample.source_indices,
        sample.fraction,
    )


class VolumeSequence:
    """Replay prealigned snapshots in increasing physical time.

    Supply pairs of `(time, scene)` or `(time, loader)`. Times are physical
    Gyr or compatible unit-bearing scalars such as a snapshot's
    `sim.properties["time"]`. For a SimArray timeline use `from_times` to
    preserve its units. Convert redshifts or scale factors before use.
    Scenes may use different grids or Voronoi generators. Place every scene
    in a common coordinate frame and use consistent field units and names.

    Construction records the timeline and references to the supplied objects.
    For bounded memory use zero-argument loaders that build one scene on demand
    from a file path. Passing resident scenes keeps those inputs in memory.

    Examples
    --------
    >>> series = VolumeSequence([("10 Myr", load_early), ("50 Myr", load_late)])
    >>> for frame in series.render(camera, transfer):
    ...     print(frame.time, frame.source_indices)
    """

    def __init__(self, snapshots: Iterable[tuple[Any, _Source]]) -> None:
        times: list[float] = []
        sources: list[_Source] = []
        for time, source in snapshots:
            value = scalar_in_units(_gyr(time), "Gyr", "time")
            if not isfinite(value) or (times and value <= times[-1]):
                raise ValueError("Snapshot times must be finite and strictly increasing.")
            if not callable(source) and not callable(getattr(source, "render", None)):
                raise TypeError("Supply a scene or a zero-argument scene loader.")
            times.append(value)
            sources.append(source)
        if not times:
            raise ValueError("Supply at least one timed snapshot.")
        self._times = tuple(times)
        self._sources = tuple(sources)

    @classmethod
    def from_times(cls, times: Iterable[Any], sources: Iterable[_Source]) -> Self:
        """Pair a time vector with one scene or loader per epoch.

        Use this for unit-bearing SimArray vectors. Iterating over such
        a vector directly drops the units on its scalar entries.

        >>> times = SimArray([10, 50], "Myr")
        >>> series = VolumeSequence.from_times(times, [load_early, load_late])
        """
        return cls(zip(_vector(times), sources, strict=True))

    def __len__(self) -> int:
        return len(self._times)

    @property
    def times(self) -> SimArray:
        """Return a detached copy of the physical snapshot times in Gyr."""
        return SimArray(self._times, "Gyr")

    def timeline(
        self, camera: Camera | CameraPath, *, times: Iterable[Any] | None = None, dissolve_frames: int | None = None
    ) -> "CameraTimeline":
        """Pair each output time with an explicit pose without loading any scenes."""
        return CameraTimeline(self, camera, times=times, dissolve_frames=dissolve_frames)

    def render(
        self,
        camera: Camera | CameraPath,
        transfer: _Transfer,
        *,
        times: Iterable[Any] | None = None,
        dissolve_frames: int | None = None,
        batch_size: int = 4096,
    ) -> Iterator[EvolutionFrame]:
        """Stream a fixed or moving view through the snapshots.

        Parameters
        ----------
        camera
            A fixed Camera or a CameraPath with one pose per output.
        transfer
            A fixed transfer function or a callback accepting a CameraSample.
            Both sides of each blend use the same transfer and camera.
        times
            Optional increasing physical output times within the snapshots.
            Bare numbers are Gyr. Choose either times or dissolve_frames.
        dissolve_frames
            By default emit one frame per snapshot at its own time. Request
            at least two frames to sample the first-to-last time interval
            uniformly, including the endpoints. Between snapshots this
            cross-dissolves already rendered linear images before exposure.
            Simulation states and particle positions are never interpolated.
        batch_size
            Positive ray batch size passed to each scene.

        Yields
        ------
        EvolutionFrame
            A frame with time, source indices and blend fraction. Unused
            snapshots are skipped. See CameraTimeline for cache lifetimes.

        Examples
        --------
        >>> for frame in series.render(camera, transfer, dissolve_frames=48):
        ...     write_frame(frame.to_rgb(white=5, softening=0.03)[::-1])
        """
        yield from self.timeline(camera, times=times, dissolve_frames=dissolve_frames).render(
            transfer, batch_size=batch_size
        )


class CameraTimeline:
    """Replay a sequence of camera samples at physical output times.

    By default each output coincides with one snapshot. For arbitrary times
    pass `times`, or choose `dissolve_frames` for equal spacing. A CameraPath
    must supply one pose per output. Its poses are never interpolated.

    With a fixed camera and transfer, rendering caches at most two adjacent
    linear images and releases each loaded scene immediately. With a moving
    camera or callback, retain at most two adjacent loaded scenes and render
    both at the requested pose. Supply loaders instead of resident volumes
    to bound memory. Iteration over the samples alone does no scene I/O.

    >>> path = CameraPath.orbit(camera, frames=24)
    >>> movie = series.timeline(path, dissolve_frames=len(path))
    >>> for frame in movie.render(transfer):
    ...     print(frame.time, frame.source_indices)
    """

    def __init__(
        self,
        series: VolumeSequence,
        camera: Camera | CameraPath,
        *,
        times: Iterable[Any] | None = None,
        dissolve_frames: int | None = None,
    ) -> None:
        if not isinstance(series, VolumeSequence) or not isinstance(camera, (Camera, CameraPath)):
            raise TypeError("Supply a VolumeSequence and a Camera or CameraPath.")
        if dissolve_frames is not None:
            if times is not None:
                raise ValueError("Choose either times or dissolve_frames.")
            if (
                isinstance(dissolve_frames, (bool, np.timedelta64))
                or not isinstance(dissolve_frames, (int, np.integer))
                or dissolve_frames < 2
            ):
                raise ValueError("dissolve_frames must be an integer of at least two.")
            if len(series) < 2:
                raise ValueError("A cross-dissolve requires at least two snapshots.")
            dissolve_frames = int(dissolve_frames)
        self._series = series
        self._camera = camera
        self._count = dissolve_frames
        self._ticks = None if times is None else tuple(_explicit(series._times, times))
        if len(self) == 0:
            raise ValueError("Supply at least one output time.")
        if isinstance(camera, CameraPath) and len(camera) != len(self):
            raise ValueError("Supply one CameraPath pose per output time.")

    def __len__(self) -> int:
        if self._ticks is not None:
            return len(self._ticks)
        return self._count if self._count is not None else len(self._series)

    def _schedule(self) -> Iterable[_Tick]:
        return self._ticks if self._ticks is not None else _schedule(self._series._times, self._count)

    def __iter__(self) -> Iterator[CameraSample]:
        for k, (time, left, right, fraction) in enumerate(self._schedule()):
            camera = self._camera[k] if isinstance(self._camera, CameraPath) else self._camera
            instant = SimArray(time, "Gyr")
            instant.flags.writeable = False
            yield CameraSample(camera, instant, (left, right), fraction)

    @property
    def times(self) -> SimArray:
        """Return the scheduled output times as a detached Gyr vector."""
        return SimArray([tick[0] for tick in self._schedule()], "Gyr")

    def snapshots(self) -> Iterator[tuple[CameraSample, Renderable]]:
        """Yield only exact snapshot samples and their scenes for measurement.

        Skip display blends without loading either source. Each selected
        loader runs on demand. The iterator itself retains no loaded scene.
        """
        for sample in self:
            if sample.is_snapshot:
                yield sample, _load(self._series._sources[sample.source_indices[0]])

    def render(self, transfer: _Transfer, *, batch_size: int = 4096) -> Iterator[EvolutionFrame]:
        """Render both contributors at each pose, then blend their linear images."""
        if (
            isinstance(batch_size, (bool, np.timedelta64))
            or not isinstance(batch_size, (int, np.integer))
            or batch_size < 1
        ):
            raise ValueError("batch_size must be a positive integer.")
        fixed = isinstance(self._camera, Camera) and not callable(transfer)
        keep_images = fixed and (self._ticks is not None or self._count is not None)
        images: dict[int, RenderResult] = {}
        scenes: dict[int, Renderable] = {}
        for sample in self:
            current = transfer(sample) if callable(transfer) else transfer
            if not isinstance(current, TransferFunction):
                raise TypeError("Supply a TransferFunction or a callback returning a TransferFunction.")
            left, right = sample.source_indices
            # A previous pose's pixels cannot contribute to a new view.
            images = {i: frame for i, frame in images.items() if keep_images and i >= left}
            scenes = {i: scene for i, scene in scenes.items() if i >= left}
            for i in (left, right):
                if i in images:
                    continue
                if not fixed and i not in scenes:
                    scenes[i] = _load(self._series._sources[i])
                images[i] = _render(
                    _load(self._series._sources[i]) if fixed else scenes[i], sample.camera, current, batch_size
                )
            yield _frame(images[left], images[right], sample, keep_images)
