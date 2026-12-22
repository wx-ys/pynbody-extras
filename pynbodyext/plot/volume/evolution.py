"""Render chronological snapshots and optionally cross-dissolve adjacent linear images."""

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

from .animation import Renderable
from .render import RenderResult
from .transfer import TransferFunction

__all__ = ["EvolutionFrame", "VolumeSequence"]

_Source = Renderable | Callable[[], Renderable]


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


def _schedule(times: tuple[float, ...], count: int | None) -> Iterator[tuple[float, int, int, float]]:
    """Yield time, source indices and right weight without a dense timeline."""
    if count is None:
        for i, time in enumerate(times):
            yield time, i, i, 0.0
        return
    if isinstance(count, (bool, np.timedelta64)) or not isinstance(count, (int, np.integer)) or count < 2:
        raise ValueError("dissolve_frames must be an integer of at least two.")
    if len(times) < 2:
        raise ValueError("A cross-dissolve requires at least two snapshots.")
    start, stop = times[0], times[-1]
    intervals = int(count) - 1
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
        right = bisect_left(times, time)
        left = max(0, right - 1)
        nearest = min((left, right), key=lambda i: abs(times[i] - time))
        if abs(times[nearest] - time) <= tolerance:
            time = times[nearest]
            left = right = nearest
            fraction = 0.0
        else:
            fraction = (time - times[left]) / (times[right] - times[left])
        if time <= previous:
            raise ValueError("The requested time grid is unresolved. Reduce dissolve_frames.")
        previous = time
        yield time, left, right, fraction


def _render(source: _Source, camera: Camera, transfer: TransferFunction, batch_size: int) -> RenderResult:
    """Release the scene returned by a loader as soon as rendering finishes."""
    scene = source() if callable(source) else source
    if not callable(getattr(scene, "render", None)):
        raise TypeError("Each loader must return a scene with a render method.")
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


def _frame(
    a: RenderResult, b: RenderResult, time: float, indices: tuple[int, int], fraction: float, dissolve: bool
) -> EvolutionFrame:
    def blend(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        if not dissolve:
            return x
        # A caller may edit a native output while its source still participates
        # in the next blend. Keep the working images private.
        if indices[0] == indices[1]:
            return x.copy()
        return (1 - fraction) * x + fraction * y

    return EvolutionFrame(
        a.camera,
        blend(a.rgb, b.rgb),
        blend(a.transmittance, b.transmittance),
        blend(a.coverage, b.coverage),
        SimArray(time, "Gyr"),
        indices,
        fraction,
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
            if np.ma.isMaskedArray(time):
                raise ValueError("Snapshot times cannot be masked.")
            value = scalar_in_units(time, "Gyr", "time")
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
        if np.ma.isMaskedArray(times) or (isinstance(times, np.ndarray) and times.ndim != 1):
            raise ValueError("Supply an unmasked one-dimensional time vector.")
        if isinstance(times, SimArray) and units.has_unit(times):
            times = times.in_units("Gyr")
        return cls(zip(times, sources, strict=True))

    def __len__(self) -> int:
        return len(self._times)

    @property
    def times(self) -> SimArray:
        """Return a detached copy of the physical snapshot times in Gyr."""
        return SimArray(self._times, "Gyr")

    def render(
        self, camera: Camera, transfer: TransferFunction, *, dissolve_frames: int | None = None, batch_size: int = 4096
    ) -> Iterator[EvolutionFrame]:
        """Stream snapshot frames or time-uniform display blends.

        Parameters
        ----------
        camera, transfer
            One fixed view and transfer function for the complete sequence.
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
            A frame with time, source indices and blend fraction. At most
            two adjacent source images are cached. Unused snapshots are skipped.

        Examples
        --------
        >>> for frame in series.render(camera, transfer, dissolve_frames=48):
        ...     write_frame(frame.to_rgb(white=5, softening=0.03)[::-1])
        """
        if not isinstance(camera, Camera) or not isinstance(transfer, TransferFunction):
            raise TypeError("Supply one Camera and one TransferFunction for the sequence.")
        if (
            isinstance(batch_size, (bool, np.timedelta64))
            or not isinstance(batch_size, (int, np.integer))
            or batch_size < 1
        ):
            raise ValueError("batch_size must be a positive integer.")
        cache: dict[int, RenderResult] = {}
        for time, left, right, fraction in _schedule(self._times, dissolve_frames):
            for i in tuple(cache):
                if i < left:
                    del cache[i]
            for i in (left, right):
                if i not in cache:
                    cache[i] = _render(self._sources[i], camera, transfer, batch_size)
            yield _frame(cache[left], cache[right], time, (left, right), fraction, dissolve_frames is not None)
