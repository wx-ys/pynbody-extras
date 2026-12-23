"""Synchronize camera poses with physical snapshot times and blend linear images."""

from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from math import isfinite
from typing import Any, ClassVar, Self

import numpy as np
from pynbody.array import SimArray

from pynbodyext.util.arrays import scalar_in_units
from pynbodyext.util.camera import Camera

from ._time import _explicit, _frame_count, _gyr, _schedule, _Tick, _vector
from .animation import CameraPath, Renderable
from .render import RenderResult, _check_batch_size
from .transfer import TransferFunction

__all__ = ["CameraSample", "CameraTimeline", "EvolutionFrame", "VolumeSequence"]

_Source = Renderable | Callable[[], Renderable]


@dataclass(frozen=True, slots=True, eq=False)
class CameraSample:
    """One view, its physical time in Gyr and the contributing snapshot indices.

    Attributes
    ----------
    camera : Camera
        Detector pose, extent and (nx, ny) resolution. Bare lengths are kpc.
    time : SimArray
        Scalar physical time in Gyr.
    source_indices : tuple[int, int]
        Left and right zero-based source indices.
    fraction : float
        Weight of the right image from 0 to 1.

    See Also
    --------
    CameraTimeline : Generate samples without loading volumes.

    Notes
    -----
    The right snapshot has weight `fraction`. At an exact snapshot the two
    indices coincide. Planning a sample requires only times and camera poses.

    A nonzero fraction denotes a display blend with no independently measured
    snapshot at that time.

    Examples
    --------
    Use a static camera and two measured gas volumes one Gyr apart.

    >>> from pynbodyext.imaging.volume import CameraSample
    >>> from pynbodyext.imaging.volume import VolumeSequence
    >>> seq = VolumeSequence([(0, gas), (1, gas)])
    >>> s = next(iter(seq.timeline(camera, times=[0.5])))
    >>> assert isinstance(s, CameraSample) and s.fraction == 0.5 and not s.is_snapshot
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

    Attributes
    ----------
    camera : Camera
        Detector pose, extent and (nx, ny) resolution. Bare lengths are kpc.
    rgb : ndarray
        Linear colour channels in (ny, nx, 3) order.
    transmittance : ndarray
        Surviving fraction of background light in [y, x] order.
    coverage : ndarray
        Fraction of ray length with valid support in [y, x] order.
    time : SimArray
        Scalar physical time in Gyr.
    source_indices : tuple[int, int]
        Left and right zero-based source indices.
    fraction : float
        Weight of the right image from 0 to 1.

    See Also
    --------
    CameraSample : Inspect scheduling before loading scenes.

    Notes
    -----
    `time` is a scalar in Gyr. At a snapshot, both zero-based source
    indices coincide and `fraction` is zero. Between snapshots the right
    source has weight `fraction`. RGB, transmittance and coverage are all
    display blends in that case and cannot be used as physical predictions.

    Apply display stretches only after blending the linear frames.

    Examples
    --------
    Render a midpoint with a fixed camera and the same measured gas at 0 and 1 Gyr.

    >>> from pynbodyext.imaging.volume import EvolutionFrame
    >>> from pynbodyext.imaging.volume import VolumeSequence, TransferFunction
    >>> seq = VolumeSequence([(0, gas), (1, gas)])
    >>> tf = TransferFunction().constant(color=(1, 0, 0))
    >>> frame = next(seq.timeline(camera, times=[0.5]).render(tf))
    >>> assert isinstance(frame, EvolutionFrame) and frame.source_indices == (0, 1) and frame.fraction == 0.5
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

    Parameters
    ----------
    snapshots : iterable
        Pairs of physical time and measured source or zero-argument loader.

    Returns
    -------
    VolumeSequence
        Snapshot schedule in Gyr with lazy loading when callables are supplied.

    See Also
    --------
    CameraTimeline : Request specific poses and output times.

    Notes
    -----
    Supply pairs of `(time, scene)` or `(time, loader)`. Times are physical
    Gyr or compatible unit-bearing scalars such as a snapshot's
    `sim.properties["time"]`. For a SimArray timeline use `from_times` to
    preserve its units. Convert redshifts or scale factors before use.
    Scenes may use different grids or Voronoi generators. Place every scene
    in a common coordinate frame and use consistent field units and names.

    Construction records the timeline and references to the supplied objects.
    For bounded memory use zero-argument loaders that build one scene on demand
    from a file path. Passing resident scenes keeps those inputs in memory.

    A cross-fade between two images describes a transition on screen. Compute
    physical trends using exact snapshots.

    Examples
    --------
    Use the same detached gas for both load functions and provide a fixed camera.

    >>> from pynbodyext.imaging.volume import VolumeSequence
    >>> import numpy as np
    >>> from pynbodyext.imaging.volume import TransferFunction
    >>> series = VolumeSequence([("10 Myr", lambda: gas), ("50 Myr", lambda: gas)])
    >>> tf = TransferFunction().constant(color=(1, 0, 0))
    >>> times = [float(frame.time) for frame in series.render(camera, tf)]
    >>> assert np.allclose(times, [0.01, 0.05])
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

    Parameters
    ----------
    series : VolumeSequence
        Measured scenes or loaders in increasing physical time.
    camera : Camera or CameraPath
        Fixed camera or one pose per requested time.
    times : Iterable[Any] | None, optional
        Physical times in Gyr within the source interval.
    dissolve_frames : int | None, optional
        Number of uniformly spaced output times instead of explicit times.

    Returns
    -------
    CameraTimeline
        Iterable of CameraSample records with separate snapshot and rendering
        iterators.

    See Also
    --------
    VolumeSequence : Provide the underlying time-ordered sources.

    Notes
    -----
    By default each output coincides with one snapshot. For arbitrary times
    pass `times`, or choose `dissolve_frames` for equal spacing. A CameraPath
    must supply one pose per output. Its poses are never interpolated.

    With a fixed camera and transfer, rendering caches at most two adjacent
    linear images and releases each loaded scene immediately. With a moving
    camera or callback, retain at most two adjacent loaded scenes and render
    both at the requested pose. Supply loaders instead of resident volumes
    to bound memory. Iteration over the samples alone does no scene I/O.

    Display interpolation uses linear images rendered at a shared pose. Use
    snapshots() for measurements at recorded source times.

    Examples
    --------
    Use an orbit of three poses, a camera and two gas snapshots at 0 and 1 Gyr.

    >>> from pynbodyext.imaging.volume import CameraTimeline
    >>> from pynbodyext.imaging.volume import CameraPath, VolumeSequence
    >>> path = CameraPath.orbit(camera, frames=3)
    >>> series = VolumeSequence([(0, gas), (1, gas)])
    >>> movie = series.timeline(path, dissolve_frames=len(path))
    >>> assert isinstance(movie, CameraTimeline) and [s.is_snapshot for s in movie] == [True, False, True]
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
        self._series = series
        self._camera = camera
        self._count = _frame_count(dissolve_frames, times, len(series), "dissolve_frames")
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
        """Yield scheduled camera poses with time in Gyr, source indices and the right image's weight."""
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
        _check_batch_size(batch_size)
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
