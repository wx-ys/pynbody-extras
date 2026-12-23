"""Plan camera trajectories and stream volume frames without choosing an encoder."""

from collections.abc import Callable, Iterable, Iterator, Sequence
from math import cos, radians, remainder, sin
from typing import Any, Protocol, Self, cast, overload, runtime_checkable

import numpy as np

from pynbodyext.util.arrays import scalar_in_units
from pynbodyext.util.camera import Camera, _check_mask, _coordinates, _unit_vector

from ._keyframes import _keyframes, _look_at, _pose
from ._time import _vector
from .render import RenderResult, _check_batch_size
from .transfer import TransferFunction

__all__ = ["CameraPath", "Renderable"]


@runtime_checkable
class Renderable(Protocol):
    """Render an eager frame for a camera path or an evolution sequence.

    Returns
    -------
    RenderResult
        The render method returns linear RGB, transmission and coverage on its
        camera grid.

    See Also
    --------
    RenderResult : Inspect the linear frame returned by render.

    Notes
    -----
    Implement render(camera, transfer, batch_size=...) for an eager volume. Supply
    positive ray batches and preserve detector order. A runtime protocol check
    tests availability of the method, so also inspect an actual frame.

    Examples
    --------
    Supply a measured Voronoi volume gas and matching 4 by 3 camera.

    >>> from pynbodyext.imaging.volume import Renderable
    >>> from pynbodyext.imaging.volume import TransferFunction
    >>> assert isinstance(gas, Renderable)
    >>> frame = gas.render(camera, TransferFunction().constant(color=(1, 0, 0)), batch_size=2)
    >>> assert frame.rgb.shape == (3, 4, 3)
    """

    def render(self, camera: Camera, transfer: TransferFunction, /, *, batch_size: int) -> RenderResult:
        """Render linear colour, transmission and coverage for a camera in batches of rays."""
        ...


def _rotate(camera: Camera, axis: np.ndarray, pivot: np.ndarray, degrees: float) -> Camera:
    """Rotate the whole initial pose. Preserve exact axis alignment at quarter turns."""
    degrees = remainder(degrees, 360)
    if not degrees:
        return camera
    if degrees % 90 == 0:
        c, s = ((1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0))[int(degrees / 90)]
    else:
        c, s = cos(radians(degrees)), sin(radians(degrees))
    x, y, z = axis
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    # Rodrigues' formula for R - I avoids adding the pivot back to a
    # nearly opposite vector when the axis point is very far from the view.
    shift = s * skew + (1 - c) * (skew @ skew)
    center = camera.center + shift @ (camera.center - pivot)
    rotation = np.eye(3) + shift
    normal = rotation @ camera.normal
    north = rotation @ camera.vertical
    return _pose(camera, center, normal, north)


class CameraPath(Sequence[Camera]):
    """A replayable sequence of cameras at a common pixel resolution.

    Parameters
    ----------
    cameras : Iterable[Camera]
        Nonempty camera iterable with a common (nx, ny) resolution.

    Returns
    -------
    CameraPath
        Ordered camera poses retaining a common detector resolution.

    See Also
    --------
    CameraTimeline : Associate camera poses with physical times.

    Notes
    -----
    Supply a nonempty iterable of cameras in display order for a custom
    trajectory. Use `orbit` for a uniform turn, `look_at` to aim at moving
    targets or `keyframes` to interpolate timed poses. The path stores only
    camera geometry. Use indexing to inspect individual views, iterate
    over the cameras to project scalars or call `render` to stream RGB frames.
    To move through an evolving volume, use `series.timeline(path, times=...)`
    on a VolumeSequence with one output time per pose.

    Changing the camera alone does not advance the physical state of a simulation.

    Examples
    --------
    Use camera as a fixed-resolution starting pose.

    >>> from pynbodyext.imaging.volume import CameraPath
    >>> path = CameraPath.orbit(camera, frames=4)
    >>> assert len(path) == 4 and path[-1].resolution == camera.resolution
    """

    _viz_kind = "camera_path_v1"

    def to_dict(self) -> dict[str, tuple[Camera, ...]]:
        """Freeze the actual views, including custom paths, without scene data."""
        return {"cameras": self._cameras}

    def __init__(self, cameras: Iterable[Camera]) -> None:
        self._cameras = tuple(cameras)
        if not self._cameras:
            raise ValueError("A camera path cannot be empty.")
        if any(not isinstance(c, Camera) for c in self._cameras):
            raise TypeError("Supply a Camera for every frame.")
        if any(c.resolution != self._cameras[0].resolution for c in self._cameras):
            raise ValueError("Every camera must have the same resolution.")

    def __len__(self) -> int:
        return len(self._cameras)

    @overload
    def __getitem__(self, index: int) -> Camera: ...
    @overload
    def __getitem__(self, index: slice) -> tuple[Camera, ...]: ...
    def __getitem__(self, index: int | slice) -> Camera | tuple[Camera, ...]:
        """Return the camera at one path index or a tuple of cameras for a slice."""
        return self._cameras[index]

    @classmethod
    def keyframes(
        cls,
        keys: Iterable[tuple[Any, Camera]] | Iterable[Camera],
        *,
        key_times: Iterable[Any] | None = None,
        times: Iterable[Any] | None = None,
        frames: int | None = None,
        easing: str = "linear",
        targets: Any = None,
    ) -> Self:
        """Interpolate poses and optics at increasing physical times.

        Parameters
        ----------
        keys
            Increasing (time, Camera) pairs of one projection and resolution.
            Bare times are Gyr. Exact key times reuse the original cameras.
        key_times
            Alternatively, pass cameras alone as keys and supply their times
            here. Use this form for a SimArray so units are converted before
            iteration over the vector would discard them.
        times
            Explicit increasing sample times within the key interval. Pass
            the same vector to `series.timeline(path, times=times)` for playback.
        frames
            Alternatively, sample a uniform grid including both endpoints.
            Without either option, return just the keys.
        easing
            Apply "linear", cubic "smooth" or "quadratic_inout" easing within
            each interval. This affects only the camera, not snapshot weights.
        targets
            Optional fixed xyz point or one per key, in kpc or compatible
            units. The keys must already aim at their targets. Interpolate
            the points and centers together to keep the target in view.

        Returns
        -------
        CameraPath
            Sampled cameras with shortest-arc orientation including roll.
            Position, depth, near distance, physical widths and field angles
            use the same eased fraction. The path stores only sampled views.

        Examples
        --------
        >>> a = Camera([0, 0, 0], [0, 0, 1], 20, 30, 64)
        >>> b = Camera([4, 0, 0], [1, 0, 0], 10, 30, 64)
        >>> path = CameraPath.keyframes([(1, a), (2, b)], frames=3)
        >>> path[1].center.tolist()
        [2.0, 0.0, 0.0]
        """
        if key_times is None:
            pairs = cast("Iterable[tuple[Any, Camera]]", keys)
        else:
            pairs = zip(_vector(key_times), cast("Iterable[Camera]", keys), strict=True)
        return cls(_keyframes(pairs, times, frames, easing, targets))

    @classmethod
    def look_at(cls, template: Camera, observers: Any, targets: Any) -> Self:
        """Aim a camera at successive xyz targets without resetting roll.

        Supply observer and target positions as (N, 3) arrays in kpc or
        compatible units. A single xyz point on either side broadcasts.
        For orthographic views, observers are slab centers. The lens and
        depth come from the template. Carry its vertical through successive
        viewing directions by the smallest rotation. A direct reversal
        turns around the current vertical.

        Examples
        --------
        >>> lens = Camera.perspective([0, 0, 0], [0, 0, 1], 60, 10, 64)
        >>> path = CameraPath.look_at(lens, [0, 0, 0], [[0, 0, 1], [0, 1, 1]])
        >>> len(path)
        2
        """
        return cls(_look_at(template, observers, targets))

    @classmethod
    def orbit(
        cls,
        camera: Camera,
        frames: int,
        *,
        axis: Any = (0, 0, 1),
        pivot: Any = None,
        sweep: Any = 360.0,
        endpoint: bool = False,
    ) -> Self:
        """Rotate the initial camera around a fixed world axis at equal angular intervals.

        Parameters
        ----------
        camera
            The first view. Its center, viewing direction and vertical
            direction rotate together, preserving roll through the poles.
        frames
            Positive frame count, including the initial camera.
        axis
            Nonzero xyz rotation axis. Positive rotations use the right-hand rule.
        pivot
            Point on the rotation axis in kpc or compatible units. Defaults to
            the slab center for parallel rays, the observer for panorama
            and fisheye views, and the midpoint of the central radial
            interval for perspective views.
        sweep
            Signed total rotation in degrees or a compatible angle.
        endpoint
            Include the end angle for an open arc. By default omit it so a
            full turn loops without repeating the first frame.

        Returns
        -------
        CameraPath
            Cameras sharing the initial projection and field of view.

        Examples
        --------
        >>> camera = Camera([0, 0, 0], [1, 0, 0], 20, 30, (240, 160), north=[0, 0, 1])
        >>> path = CameraPath.orbit(camera, frames=60)
        >>> path[15].normal.tolist()
        [0.0, 1.0, 0.0]
        """
        if not isinstance(camera, Camera):
            raise TypeError("Supply a Camera as the initial view.")
        if isinstance(frames, bool) or not isinstance(frames, (int, np.integer)) or frames <= 0:
            raise ValueError("frames must be a positive integer.")
        if not isinstance(endpoint, bool):
            raise ValueError("endpoint must be a Boolean.")
        direction = _unit_vector(axis)
        if pivot is None:
            pivot = camera.center
            if camera.projection == "perspective":
                pivot = pivot + (camera.near + camera.depth / 2) * camera.normal
        point = _coordinates(pivot, "kpc")
        if point.shape != (3,):
            raise ValueError("Supply a single xyz pivot.")
        _check_mask(sweep)
        angle = scalar_in_units(sweep, "deg", "sweep")
        steps = max(1, int(frames) - int(endpoint))
        return cls(_rotate(camera, direction, point, angle * (i / steps)) for i in range(frames))

    def render(
        self,
        scene: Renderable,
        transfer: TransferFunction | Callable[[Camera], TransferFunction],
        *,
        batch_size: int = 4096,
    ) -> Iterator[RenderResult]:
        """Yield one linear image per camera on demand.

        Parameters
        ----------
        scene
            A volume with a `render(camera, transfer, batch_size=...)` method.
        transfer
            A fixed transfer function or a callable returning one for each
            camera. For line-of-sight velocities, update the projected field
            for each view before rendering.
        batch_size
            Maximum number of rays per batch, passed to the scene.

        Yields
        ------
        RenderResult
            The next frame, with the lower edge in row zero. Use fixed white
            and softening values in `to_rgb` for consistent exposure.

        Examples
        --------
        >>> for frame in path.render(scene, transfer):
        ...     write_frame(frame.to_rgb(white=5, softening=0.03)[::-1])
        """
        _check_batch_size(batch_size)
        for camera in self:
            current = transfer(camera) if callable(transfer) else transfer
            if not isinstance(current, TransferFunction):
                raise TypeError("Supply a TransferFunction or a callback returning a TransferFunction.")
            yield scene.render(camera, current, batch_size=batch_size)
