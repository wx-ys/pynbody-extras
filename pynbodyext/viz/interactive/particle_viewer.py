"""Move a local or remote particle camera with the shared canvas controls."""

from __future__ import annotations

from typing import Any

import numpy as np  # noqa: TC002 - public annotations

from pynbodyext.imaging.volume.multiband import _number
from pynbodyext.util.camera import Camera
from pynbodyext.viz.particle_remote import RemoteParticles
from pynbodyext.viz.particle_scene import ParticleScene, _ranges

from . import _navigation as nav
from ._canvas import CameraEvents


class _PreviewCanvas(CameraEvents):
    viewer: ParticleViewer

    def draw(self, pixels: np.ndarray) -> None:
        self.timer.stop()
        x, y = self.viewer.camera.edges
        extent = (float(x[0]), float(x[-1]), float(y[0]), float(y[-1]))
        if self.artist is None:
            self.artist = self.ax.imshow(pixels, origin="lower", extent=extent, interpolation="nearest")
        else:
            self.artist.set_data(pixels)
            self.artist.set_extent(extent)
        self.ax.set(xlim=extent[:2], ylim=extent[2:], title=f"Particle RGB · {pixels.shape[1]} × {pixels.shape[0]}")
        self.ax.figure.canvas.draw_idle()
        if self.viewer._full is None and self.drag is None:
            self.timer.start()


class ParticleViewer:
    """Navigate a display-only particle preview locally or through a worker.

    Parameters
    ----------
    source : ParticleScene or RemoteParticles
        A live scene or connected client.
    camera : Camera
        Initial orthographic camera, also the home pose.
    preview_size : int
        Maximum side while moving. The idle timer returns to camera resolution.
    **options : keyword arguments
        Passed to the source preview, including exposure, cuts and min_radius_px.

    See Also
    --------
    explore_particles : Prepare the viewer.
    explore : Inspect measured scalar maps.

    Notes
    -----
    Camera and display changes are synchronous. A remote source transfers
    quantized pixels. Refinement still uses the selected display approximations.

    Examples
    --------
    >>> from pynbodyext import viz
    >>> cam = viz.Camera((0, 0, 0), (0, 0, 1), (4, 2), 4, (16, 8))
    >>> source = viz.particles({"pos": [[0, 0, 0]], "mass": [1]})
    >>> viewer = viz.explore_particles(source, cam, preview_size=8)
    >>> assert viewer.preview().shape == (4, 8, 3)
    >>> assert viewer.refine().shape == (8, 16, 3)
    """

    def __init__(
        self, source: ParticleScene | RemoteParticles, camera: Camera, *, preview_size: int = 128, **options: Any
    ) -> None:
        if not isinstance(source, (ParticleScene, RemoteParticles)):
            raise TypeError("Choose a ParticleScene or RemoteParticles client.")
        if not isinstance(camera, Camera) or camera.projection != "orthographic":
            raise ValueError("An orthographic camera is required.")
        if type(preview_size) is not int or preview_size <= 0:
            raise ValueError("preview_size must be a positive integer.")
        if "comm" in options:
            raise ValueError("Use collective projection from a synchronized batch loop.")
        self._source = source
        self._home = self._camera = camera
        self._side = preview_size
        self._options = options
        self._canvas: _PreviewCanvas | None = None
        self._full: np.ndarray | None = None

    @property
    def camera(self) -> Camera:
        """Current pose at the requested output resolution."""
        return self._camera

    def _update(self, camera: Camera, **options: Any) -> None:
        previous = self._camera, self._options, self._full
        self._camera, self._options, self._full = camera, {**self._options, **options}, None
        if self._canvas is not None:
            try:
                pixels = self.preview()
            except Exception:
                self._camera, self._options, self._full = previous
                raise
            self._canvas.draw(pixels)

    def rotate(self, yaw: float, pitch: float = 0.0) -> None:
        """Rotate in degrees about the moving vertical and horizontal axes."""
        self._update(nav.rotate(self.camera, yaw, pitch))

    def pan(self, dx: Any, dy: Any) -> None:
        """Shift along screen right and up by physical lengths in kpc."""
        self._update(nav.pan(self.camera, dx, dy))

    def focus(self, pixel: tuple[int, int]) -> None:
        """Centre on a detector pixel (x, y) without changing the depth."""
        x, y = pixel
        nx, ny = self.camera.resolution
        if not 0 <= x < nx or not 0 <= y < ny:
            raise ValueError("Choose a detector pixel.")
        a, b = self.camera.edges
        self.pan(float(a[x] + a[x + 1]) / 2, float(b[y] + b[y + 1]) / 2)

    def zoom(self, factor: float) -> None:
        """Divide the field of view by a positive factor."""
        self._update(nav.zoom(self.camera, factor))

    def home(self) -> None:
        """Return to the initial camera while retaining exposure and filters."""
        self._update(self._home)

    def select(self, **cuts: tuple[float, float]) -> None:
        """Replace scalar [low, high) filters or clear them by passing no arguments."""
        self._update(self.camera, cuts=_ranges(cuts))

    def set_exposure(self, exposure: float) -> None:
        """Apply a positive multiplier before exponential saturation."""
        self._update(self.camera, exposure=_number(exposure, "exposure"))

    def preview(self) -> np.ndarray:
        """Request a motion preview or reuse the most recent refined RGB frame."""
        if self._full is not None:
            return self._full
        camera = self.camera
        scale = self._side / max(camera.resolution)
        if scale < 1:
            shape = tuple(max(1, round(n * scale)) for n in camera.resolution)
            camera = nav.changed(camera, resolution=shape)
        values = self._source.preview(camera, **self._options)
        if scale >= 1:
            self._full = values
        return values

    def refine(self) -> np.ndarray:
        """Recompute a display frame at output resolution, keeping current options."""
        self._full = self._source.preview(self.camera, **self._options)
        if self._canvas is not None:
            self._canvas.draw(self._full)
        return self._full

    def show(self, *, ax: Any = None, block: bool | None = None) -> Any:
        """Attach drag, Shift-drag, double click, wheel and home controls to axes."""
        new = ax is None
        if new:
            import matplotlib.pyplot as plt

            _, ax = plt.subplots(layout="constrained")
        if self._canvas is not None:
            self._canvas.disconnect(remove=True)
        self._canvas = _PreviewCanvas(self, ax, colorbar=False)
        try:
            self._canvas.draw(self.preview())
        except Exception:
            self.disconnect()
            raise
        if new:
            plt.show(block=block)
        return ax

    def disconnect(self) -> None:
        """Release callbacks and the timer while leaving the caller's connection open."""
        if self._canvas is not None:
            self._canvas.disconnect()
            self._canvas = None


def explore_particles(
    source: ParticleScene | RemoteParticles, camera: Camera, *, preview_size: int = 128, **options: Any
) -> ParticleViewer:
    """Create a particle viewer with the same controls on local and remote data.

    Parameters
    ----------
    source : ParticleScene or RemoteParticles
        Population selection or a connected rendering worker.
    camera : Camera
        Orthographic camera in the particle frame.
    preview_size : int, default 128
        Maximum intermediate side in pixels.
    **options : keyword arguments
        Display options passed to source.preview().

    Returns
    -------
    ParticleViewer
        Interactive display. Call show() to attach a Matplotlib window.

    See Also
    --------
    particles : Specify populations and colour scales.
    serve_particles : Render on the far side of a binary pipe.

    Notes
    -----
    A display filter changes which particles contribute to the preview.
    For scientific maps work from a measured source and an explicit View.

    Examples
    --------
    >>> from pynbodyext import viz
    >>> data = {"pos": [[0, 0, 0]], "mass": [1], "temp": [1e6]}
    >>> camera = viz.Camera((0, 0, 0), (0, 0, 1), 5, 5, 32)
    >>> session = viz.explore_particles(viz.particles(data), camera)
    >>> session.select(temp=(1e3, 1e5))
    >>> assert session.refine().max() == 0
    """
    return ParticleViewer(source, camera, preview_size=preview_size, **options)
