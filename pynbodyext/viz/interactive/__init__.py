"""Explore measured scenes without coupling display state to observation recipes."""

from __future__ import annotations

import time
import warnings
import weakref
from collections.abc import Iterable, Iterator  # noqa: TC003 - public annotations
from dataclasses import replace
from pathlib import Path  # noqa: TC003 - public annotations
from typing import Any, Literal

import numpy as np

from pynbodyext.calculate import Observation, View, VolumeData
from pynbodyext.calculate.store import RecordRef
from pynbodyext.calculate.study.table import SavedResultRef
from pynbodyext.imaging.image import ImageData  # noqa: TC001 - public annotations
from pynbodyext.imaging.volume import Camera, CameraPath, JointScene, VoronoiVolume
from pynbodyext.imaging.volume.multiband import _number
from pynbodyext.util._integers import as_integer
from pynbodyext.viz.colors import color_limits
from pynbodyext.viz.diagnostics import RayProfile, ray_profile
from pynbodyext.viz.effects import hdr_rgb, surface_rgb
from pynbodyext.viz.leaves import LeafVolume
from pynbodyext.viz.scenes import Scene, scene
from pynbodyext.viz.sph_camera import _SPHVolume
from pynbodyext.viz.storage import load

from . import _navigation as nav
from ._canvas import Canvas
from ._recording import Bookmark, DisplayState, Recording, _name, fields

_Backend = Literal["numpy", "gpu", "auto"]


class Explorer:
    """A live measured scene, immutable View settings and transient display buffers.

    Parameters
    ----------
    source : Scene
        Measured scene retained by this session.
    state : DisplayState
        Initial camera request, selected field and display configuration.
    preview_size : int
        Maximum side of the low-resolution preview in pixels.
    fps : float
        Target refresh rate in frames per second.
    backend : {'numpy', 'gpu', 'auto'}
        Rendering backend for display effects.
    ref : SavedResultRef | None
        Pinned database version for recording if available.
    focus_field : str
        Physical scalar used when focusing into the scene.

    Returns
    -------
    Explorer
        Session retaining the full detector and current field.

    See Also
    --------
    explore : Choose the initial field and preview budget.

    Notes
    -----
    Use explore() to create a viewer. Keep its input unchanged while it is live.
    An observation belongs to the current camera. Display-only edits reuse it.

    Call observe for measured maps. Preview sampling and colour changes are for
    inspection only.

    Examples
    --------
    Use a measured volume and a request for the column map at three by two pixels.

    >>> from pynbodyext import viz
    >>> viewer = viz.explore(volume, request, preview_size=1)
    >>> assert viewer.observe().image("column").data.shape == (2, 3)
    """

    def __init__(
        self,
        source: Scene,
        state: DisplayState,
        *,
        preview_size: int,
        fps: float,
        backend: _Backend,
        ref: SavedResultRef | None,
        focus_field: str,
    ) -> None:
        self._scene = source
        self._ref = ref
        self._state = state
        self._home = state.view.camera
        self._recording = Recording()
        self._link: CameraLink | None = None
        self._canvas: Canvas | None = None
        self._full: Observation | None = None
        self._preview: Observation | None = None
        self._max_side = as_integer(preview_size, "preview_size")
        self._side = self._max_side
        self._fps = _number(fps, "fps")
        if backend not in ("numpy", "auto", "gpu"):
            raise ValueError("Choose numpy, auto or gpu for display effects.")
        self._backend = backend
        self.focus_field = _name(focus_field)

    @property
    def view(self) -> View:
        """The current full-resolution scientific request, suitable for binding."""
        return self._state.view

    @property
    def camera(self) -> Camera:
        """Return the camera defining the explorer's current view."""
        return self.view.camera

    @property
    def field(self) -> str:
        """Return the name of the currently selected field."""
        return self._state.field

    @property
    def fields(self) -> tuple[str, ...]:
        """List the fields available in the explorer's current view."""
        return fields(self.view)

    @property
    def artist(self) -> Any:
        """Return the current canvas artist or None if the explorer has no canvas."""
        return None if self._canvas is None else self._canvas.artist

    def _apply(self, state: DisplayState, *, publish: bool = True) -> None:
        moved = state.view.camera.to_dict() != self.camera.to_dict()
        if moved:
            self._full = self._preview = None
        self._state = state
        self._recording.capture(state)
        if moved and publish and self._link is not None:
            self._link.update(self)
        if self._canvas is not None:
            self._canvas.draw()

    def _move(self, camera: Camera, *, publish: bool = True) -> None:
        self._apply(replace(self._state, view=replace(self.view, camera=camera)), publish=publish)

    def rotate(self, yaw: float, pitch: float = 0.0) -> None:
        """Turn about the camera vertical then horizontal by angles in degrees."""
        self._move(nav.rotate(self.camera, yaw, pitch))

    def pan(self, dx: Any, dy: Any) -> None:
        """Translate the camera in its detector plane.

        Bare distances are kpc.
        """
        self._move(nav.pan(self.camera, dx, dy))

    def zoom(self, factor: float) -> None:
        """Divide the slab width, tangent span or fisheye field angle by factor."""
        self._move(nav.zoom(self.camera, factor))

    def center_on(self, position: Any) -> None:
        """Move the slab centre or radial observer to a physical xyz position."""
        self._move(nav.position(self.camera, position))

    def home(self) -> None:
        """Restore the initial camera without changing the display style."""
        self._move(self._home)

    def inspect(self, pixel: tuple[int, int], *, field: str | None = None) -> RayProfile:
        """Trace one full detector pixel, independently of the onscreen sampling."""
        return ray_profile(self._scene, self.camera, pixel=pixel, fields=None if field is None else (field,))

    def focus(
        self,
        pixel: tuple[int, int],
        *,
        field: str | None = None,
        method: str = "peak_density",
        threshold: Any = None,
        depth: Any = None,
    ) -> np.ndarray | None:
        """Centre a slab or aim a radial camera at a world point.

        Empty rays keep the pose. For overlapping SPH kernels give an
        explicit depth in kpc from the near endpoint.
        """
        if (
            isinstance(self._scene._backend, _SPHVolume)
            and depth is None
            and method == "peak_density"
            and threshold is None
        ):
            warnings.warn(
                "Overlapping SPH kernels have no unique peak segment. Use focus(pixel, depth=...) in kpc.",
                RuntimeWarning,
                stacklevel=2,
            )
            return None
        point = nav.target(
            self._scene,
            self.camera,
            pixel,
            field=self.focus_field if field is None else field,
            method=method,
            threshold=threshold,
            depth=depth,
        )
        if point is not None:
            if self.camera.projection == "orthographic":
                self.center_on(point)
            else:
                # At zero entry depth the hit can be the observer itself.
                index = int(pixel[0]) * self.camera.resolution[1] + int(pixel[1])
                _, far = self.camera.rays(index, index + 1)
                self._move(CameraPath.look_at(self.camera, [self.camera.center], far)[0])
        return point

    def show_field(self, field: str) -> None:
        """Select a measured output.

        Reset the old field's unit-dependent limits.
        """
        self._apply(replace(self._state, field=field, limits=None, shade=False, white=None))

    def show_rgb(self, *, white: float = 1.0) -> None:
        """Display the requested render at the given white point on a standard RGB canvas."""
        self._apply(replace(self._state, shade=False, white=white))

    def set_colormap(self, cmap: str, *, scale: str = "linear", limits: tuple[float, float] | None = None) -> None:
        """Choose a palette and fixed bounds or fit fresh percentile limits on each display."""
        self._apply(replace(self._state, cmap=cmap, scale=scale, limits=limits, shade=False, white=None))

    def lock_colors(self) -> None:
        """Freeze the current map's robust limits across camera changes."""
        self._apply(replace(self._state, limits=color_limits(self.preview(), scale=self._state.scale)))

    def shade(self, enabled: bool = True) -> None:
        """Shade a measured orthographic depth map, using the chosen effects backend."""
        self._apply(replace(self._state, shade=enabled, white=None))

    def _measure(self, request: View) -> Observation:
        result = self._scene.observe(request)
        if not isinstance(result, Observation):
            raise TypeError("The explorer requires a measured scene.")
        # The artist and the caller can borrow the same full-resolution map.
        # Protect these session-owned buffers against accidental in-place display edits.
        for image in (*result.images.values(), *(result.bands.values() if result.bands is not None else ())):
            image.data.flags.writeable = False
        return result

    def observe(self) -> Observation:
        """Return a complete measurement for the exact current View, independent of preview."""
        if self._full is None:
            self._full = self._measure(self.view)
            self._preview = None
        return self._full

    def _sample(self) -> Observation:
        if self._full is not None:
            return self._full
        if self._preview is None:
            shape = self.camera.resolution
            if self._side >= max(shape):
                return self.observe()
            resolution = tuple(max(1, round(n * self._side / max(shape))) for n in shape)
            start = time.perf_counter()
            camera = nav.changed(self.camera, resolution=resolution)
            self._preview = self._measure(replace(self.view, camera=camera))
            # Estimate pixel throughput and damp changes after a single expensive frame.
            elapsed = max(time.perf_counter() - start, 1e-6)
            change = np.clip((elapsed * self._fps) ** (-0.35), 0.5, 2.0)
            self._side = min(self._max_side, max(1, round(self._side * change)))
        return self._preview

    def preview(self) -> ImageData:
        """Borrow the read-only scalar preview.

        Resolution is adaptive and may be reduced.
        """
        obs = self._sample()
        return obs.image(self.field) if self.field in obs.images else obs.band(self.field)

    def rgb(self, *, white: float = 1.0) -> np.ndarray:
        """Get a linear HDR preview of a requested render, including highlights above one."""
        return hdr_rgb(self._sample().to_frame(), white=white, backend=self._backend)

    def _pixels(self, image: ImageData) -> np.ndarray:
        if self._state.white is not None:
            return np.clip(self.rgb(white=self._state.white), 0.0, 1.0)
        if self._state.shade:
            return surface_rgb(image, backend=self._backend)
        return image.data

    def refine(self) -> None:
        """Finish the latest pose immediately, including on noninteractive backends."""
        self.observe()
        if self._canvas is not None:
            self._canvas.draw()

    def show(self, *, ax: Any = None, block: bool | None = None, colorbar: bool = True) -> Any:
        """Attach to supplied axes or create and show a Matplotlib window."""
        new = ax is None
        if new:
            import matplotlib.pyplot as plt

            _, ax = plt.subplots(layout="constrained")
        if self._canvas is not None:
            self._canvas.disconnect(remove=True)
        self._canvas = Canvas(self, ax, colorbar=colorbar)
        try:
            self._canvas.draw()
        except Exception:
            self.disconnect()
            raise
        if new:
            plt.show(block=block)
        return ax

    def disconnect(self) -> None:
        """Release mouse, timer and camera link subscriptions."""
        if self._canvas is not None:
            self._canvas.disconnect()
            self._canvas = None
        if self._link is not None:
            self._link.remove(self)

    def record(self) -> None:
        """Begin a fresh camera and style recording, retaining named bookmarks."""
        self._recording.record(self._state)

    def stop(self) -> None:
        """Stop recording the interaction clock."""
        self._recording.start = None

    def bookmark(self, name: str, *, particle_ids: Iterable[int] = (), pixel: tuple[int, int] | None = None) -> None:
        """Remember the current view, optional original particle IDs and a detector pixel."""
        self._recording.bookmarks[_name(name)] = Bookmark.create(self._state, particle_ids, pixel)

    def restore(self, name: str) -> Bookmark:
        """Return to a stored pose and display state and return its selection."""
        b = self._recording.bookmarks[name]
        self._apply(b.state)
        return b

    def camera_path(self, *, frames: int | None = None, easing: str = "linear") -> CameraPath:
        """Interpolate the recorded cameras using relative interaction times."""
        return self._recording.path(frames, easing)

    def playback(self) -> Iterator[DisplayState]:
        """Apply discrete recorded settings in order and yield each state for inspection."""
        if self._recording.start is not None:
            raise ValueError("Stop recording before playback.")
        for _, state in self._recording.events:
            self._apply(state)
            yield state

    def export_recipe(self, path: str | Path | None = None) -> dict[str, Any]:
        """Return a JSON-compatible recipe and optionally write it to a path."""
        return self._recording.dump(
            self._state,
            self._ref,
            path,
            home=self._home,
            focus_field=self.focus_field,
            preview_size=self._max_side,
            fps=self._fps,
        )


class CameraLink:
    """Synchronize selected camera settings across sessions in a common physical frame.

    Parameters
    ----------
    members : tuple[Explorer, ...]
        At least two distinct unlinked sessions in one physical frame.
    sync : tuple[str, ...]
        Nonempty subset of orientation, center and width without duplicates.

    Returns
    -------
    CameraLink
        Group handle with disconnect and remove operations.

    See Also
    --------
    link : Join existing sessions.

    Notes
    -----
    Updates propagate once from the moving viewer to the other sessions. Keep
    references to each viewer. Disconnect the group before linking a member
    elsewhere.

    Examples
    --------
    Use the same measured volume and request in two sessions.

    >>> from pynbodyext import viz
    >>> import numpy as np
    >>> a = viz.explore(volume, request)
    >>> b = viz.explore(volume, request)
    >>> g = viz.link(a, b, sync=("center",))
    >>> a.pan(1, 0)
    >>> assert np.allclose(a.camera.center, b.camera.center)
    >>> g.disconnect()
    """

    def __init__(self, members: tuple[Explorer, ...], sync: tuple[str, ...]) -> None:
        if (
            len(set(members)) < 2
            or len(set(members)) != len(members)
            or not all(isinstance(v, Explorer) for v in members)
        ):
            raise ValueError("Choose at least two distinct explorers.")
        if not sync or len(set(sync)) != len(sync) or not set(sync) <= {"orientation", "center", "width"}:
            raise ValueError("Link distinct orientation, center or width settings.")
        if any(v._link is not None for v in members):
            raise ValueError("Disconnect the existing camera link first.")
        self._members = weakref.WeakSet(members)
        self._sync = sync
        self.update(members[0])
        for v in members:
            v._link = self

    def update(self, source: Explorer) -> None:
        """Propagate synchronized camera settings from one viewer to the others without rebroadcasting."""
        changes = [
            (other, nav.linked(source.camera, other.camera, self._sync))
            for other in self._members
            if other is not source
        ]
        for viewer, cam in changes:
            if cam.to_dict() != viewer.camera.to_dict():
                viewer._move(cam, publish=False)

    def remove(self, viewer: Explorer) -> None:
        """Unlink a viewer and disconnect the group if fewer than two viewers remain."""
        self._members.discard(viewer)
        viewer._link = None
        if len(self._members) < 2:
            self.disconnect()

    def disconnect(self) -> None:
        """Stop sharing camera changes while retaining the individual poses."""
        for viewer in self._members:
            viewer._link = None
        self._members.clear()


def link(*viewers: Explorer, sync: Iterable[str] = ("orientation", "center", "width")) -> CameraLink:
    """Adopt selected camera parameters from the first viewer and keep them synchronized.

    Parameters
    ----------
    *viewers : Explorer
        At least two distinct unlinked sessions in one physical frame.
    sync : Iterable[str], default ('orientation', 'center', 'width')
        Nonempty subset of orientation, center and width without duplicates.

    Returns
    -------
    CameraLink
        Handle for disconnecting camera synchronization.

    See Also
    --------
    explore : Open independent measured sessions.

    Notes
    -----
    Orientation, centre and width can be linked independently. Detector resolution
    and field selection stay local. The first update immediately propagates the
    selected settings. Disconnecting keeps each current pose.

    Examples
    --------
    Let volume be measured and request be a camera View on it.

    >>> from pynbodyext import viz
    >>> import numpy as np
    >>> a = viz.explore(volume, request)
    >>> b = viz.explore(volume, request, resolution=(4, 3))
    >>> g = viz.link(a, b, sync=("orientation",))
    >>> a.rotate(25)
    >>> assert np.allclose(a.camera.normal, b.camera.normal) and b.camera.resolution == (4, 3)
    >>> g.disconnect()
    """
    return CameraLink(viewers, tuple(sync))


def explore(
    source: Any,
    view: View,
    *,
    field: str | None = None,
    preview_size: int = 128,
    fps: float = 20.0,
    resolution: int | tuple[int, int] | None = None,
    focus_field: str = "rho",
    backend: _Backend = "numpy",
    db: Any = None,
) -> Explorer:
    """Prepare an interactive session from a measured scene or a pinned database reference.

    Parameters
    ----------
    source : object
        Measured volume, mesh, Scene including Scene.sph(), or pinned database reference.
    view : View
        Camera settings and at least one named output.
    field : str | None, optional
        Initial display channel. Omit to show the first output.
    preview_size : int, default 128
        Maximum side of the low-resolution preview in pixels.
    fps : float, default 20.0
        Target refresh rate in frames per second.
    resolution : int | tuple[int, int] | None, optional
        Positive target dimensions. A scalar requests equal counts.
    focus_field : str, default 'rho'
        Physical scalar used when focusing into the scene.
    backend : {'numpy', 'gpu', 'auto'}, default 'numpy'
        Rendering backend for display effects.
    db : Database, optional
        Open database owning the pinned result and its storage codec.

    Returns
    -------
    Explorer
        Live session ready for camera edits, observations and recording.

    See Also
    --------
    link : Compare two sessions in the same frame.

    Notes
    -----
    A flat image cannot support new camera orientations. Keep the volume fixed
    during the session. Shrinking the preview reduces interactive work while the
    original detector is available through observe(). SPH scenes support
    explicit focus depths. Use the same detached scene for unpinned replay.

    Examples
    --------
    Use a measured volume and a View named request with a column projection.

    >>> from pynbodyext import viz
    >>> v = viz.explore(volume, request, field="column")
    >>> assert v.field == "column" and v.camera.resolution == request.camera.resolution
    """
    if not isinstance(view, View) or not fields(view):
        raise ValueError("Supply a View with at least one output.")
    if resolution is not None:
        n = (resolution, resolution) if np.ndim(resolution) == 0 else resolution
        view = replace(view, camera=nav.changed(view.camera, resolution=n))
    state = DisplayState(view, fields(view)[0] if field is None else field)
    ref = None
    if isinstance(source, (SavedResultRef, RecordRef)):
        if db is None or source.version_id is None:
            raise ValueError("Supply db and a pinned reference.")
        ref = source if isinstance(source, SavedResultRef) else SavedResultRef(db.database_id, source)
        source = load(db, ref)
    measured = scene(source)
    if isinstance(measured._backend, _SPHVolume):
        measured._backend.validate(view)
    elif not isinstance(measured._backend, (VolumeData, VoronoiVolume, JointScene, LeafVolume)):
        raise TypeError("Supply a measured volume, mesh or SPH scene. An image alone cannot be rotated.")
    return Explorer(
        measured, state, preview_size=preview_size, fps=fps, backend=backend, ref=ref, focus_field=focus_field
    )


def replay(
    recipe: dict[str, Any] | str | Path, *, source: Any = None, db: Any = None, backend: _Backend = "numpy"
) -> Explorer:
    """Restore a recorded exploration with its measured source or pinned database version.

    Parameters
    ----------
    recipe : dict[str, Any] | str | Path
        Exported recording dictionary or path to its JSON file.
    source : object, optional
        Original measured source for recipes without a database reference.
    db : Database, optional
        Open database owning the pinned result and its storage codec.
    backend : {'numpy', 'gpu', 'auto'}, default 'numpy'
        Rendering backend for display effects.

    Returns
    -------
    Explorer
        Restored display and camera state with its recording.

    See Also
    --------
    explore : Start a new session on measured data.

    Notes
    -----
    Pinned recipes require the owning database and reject a substitute source. An
    unpinned recipe needs the original volume. A recording stores settings, so
    changing the source changes measured pixels.

    Examples
    --------
    Use the original measured volume and camera request to check an unpinned round
    trip.

    >>> from pynbodyext import viz
    >>> import numpy as np
    >>> v = viz.explore(volume, request)
    >>> v.pan(1, 0)
    >>> again = viz.replay(v.export_recipe(), source=volume)
    >>> assert np.allclose(again.camera.center, v.camera.center)
    """
    recording, state, stored, home, controls = Recording.read(recipe)
    if stored is not None:
        if source is not None:
            raise ValueError("Use the pinned database source.")
        source = SavedResultRef.from_dict(stored)
    elif source is None:
        raise ValueError("Supply the original measured source for this recipe.")
    viewer = explore(source, state.view, db=db, backend=backend, **controls)
    viewer._home = home
    viewer._recording = recording
    viewer._state = state
    return viewer
