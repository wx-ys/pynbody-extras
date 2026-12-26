"""Translate Matplotlib events into operations on the current measured view."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from pynbodyext.plot.image import get_cmap
from pynbodyext.viz.colors import _norm, color_limits

if TYPE_CHECKING:
    from . import Explorer


def show_canvas(viewer: Any, canvas: type[CameraEvents], ax: Any, block: bool | None, *, colorbar: bool) -> Any:
    new = ax is None
    if new:
        import matplotlib.pyplot as plt

        _, ax = plt.subplots(layout="constrained")
    if viewer._canvas is not None:
        viewer._canvas.disconnect(remove=True)
    viewer._canvas = canvas(viewer, ax, colorbar=colorbar)
    try:
        viewer._canvas.draw()
    except Exception:
        viewer.disconnect()
        if new:
            plt.close(ax.figure)
        raise
    if new:
        plt.show(block=block)
    return ax


class CameraEvents:
    """Keep one image artist, one idle timer and the latest requested pose."""

    def __init__(self, viewer: Any, ax: Any, *, colorbar: bool) -> None:
        self.viewer = viewer
        self.ax = ax
        self.artist: Any = None
        self.colorbar = colorbar
        self.bar: Any = None
        self.drag: tuple[float, float, bool] | None = None
        canvas = ax.figure.canvas
        self.timer = canvas.new_timer(interval=240)
        self.timer.single_shot = True
        self.timer.add_callback(self._refine)
        self.handlers = [
            canvas.mpl_connect(event, fn)
            for event, fn in (
                ("button_press_event", self.press),
                ("motion_notify_event", self.motion),
                ("button_release_event", self.release),
                ("scroll_event", self.scroll),
                ("key_press_event", self.key),
                ("close_event", self.close),
            )
        ]

    def _refine(self) -> None:
        # Matplotlib interprets a zero return value as a request to unsubscribe.
        self.viewer.refine()

    def _inside(self, event: Any) -> bool:
        return event.inaxes is self.ax and not self.ax.get_navigate_mode()

    def press(self, event: Any) -> None:
        if event.button != 1 or not self._inside(event):
            return
        camera = self.viewer.camera
        if event.dblclick:
            self.drag = None
            x, y = (
                int(np.searchsorted(np.asarray(edge), value, side="right")) - 1
                for edge, value in zip(camera.edges, (event.xdata, event.ydata), strict=True)
            )
            if (
                0 <= x < camera.resolution[0]
                and 0 <= y < camera.resolution[1]
                and (camera.projection != "fisheye" or camera.valid_pixels[x, y])
            ):
                self.viewer.focus((x, y))
        else:
            self.timer.stop()
            self.drag = (event.x, event.y, event.key == "shift")

    def release(self, event: Any) -> None:
        if self.drag is not None:
            self.drag = None
            if self.viewer._full is None:
                self.timer.start()

    def motion(self, event: Any) -> None:
        if self.drag is None or not self._inside(event):
            return
        x, y, shift = self.drag
        dx = (event.x - x) / self.ax.bbox.width
        dy = (event.y - y) / self.ax.bbox.height
        self.drag = (event.x, event.y, shift)
        if shift:
            camera = self.viewer.camera
            width, height = camera.to_dict()["width"] if camera.projection == "orthographic" else (camera.depth,) * 2
            self.viewer.pan(-dx * width, -dy * height)
        else:
            self.viewer.rotate(-dx * 180, dy * 180)

    def scroll(self, event: Any) -> None:
        if self._inside(event) and self.viewer.camera.projection != "panorama":
            self.viewer.zoom(1.2**event.step)

    def key(self, event: Any) -> None:
        if self._inside(event) and event.key == "0":
            self.viewer.home()

    def close(self, event: Any) -> None:
        self.viewer.disconnect()

    def disconnect(self, *, remove: bool = False) -> None:
        self.timer.stop()
        self.timer.remove_callback(self._refine)
        for handler in self.handlers:
            self.ax.figure.canvas.mpl_disconnect(handler)
        self.handlers.clear()
        if remove:
            if self.bar is not None:
                self.bar.remove()
            if self.artist is not None:
                self.artist.remove()


class Canvas(CameraEvents):
    """Draw a scientific Explorer on the shared camera controls."""

    viewer: Explorer

    def draw(self) -> None:
        self.timer.stop()
        v = self.viewer
        image = v.preview()
        state = v._state
        pixels = v._pixels(image)
        if self.artist is None:
            self.artist = self.ax.imshow(pixels, origin="lower", interpolation="nearest", extent=image.extent)
        else:
            self.artist.set_data(pixels)
            self.artist.set_extent(image.extent)
        if pixels.ndim == 2:
            limits = state.limits
            if limits is None:
                try:
                    limits = color_limits(image, scale=state.scale)
                except ValueError:
                    # Blank regions must stay navigable.
                    limits = (1.0, 10.0) if state.scale == "log" else (-1.0, 1.0)
            self.artist.set_cmap(get_cmap(state.cmap))
            self.artist.set_norm(_norm(state.scale, limits))
            if state.scale == "log":
                self.artist.set_data(np.ma.masked_less_equal(pixels, 0))
            if self.colorbar:
                if self.bar is None:
                    self.bar = self.ax.figure.colorbar(self.artist, ax=self.ax, shrink=0.83)
                self.bar.ax.set_visible(True)
                self.bar.set_label("" if image.units is None else str(image.units))
        elif self.bar is not None:
            self.bar.ax.set_visible(False)
        x, y = v.camera.edges
        self.ax.set(xlim=(x[0], x[-1]), ylim=(y[0], y[-1]))
        pending = v._full is None
        size = f"{image.shape[1]} × {image.shape[0]}"
        status = "preview" if pending else "full"
        show_units = image.units is not None and (self.bar is None or state.shade)
        units = f" [{image.units}]" if show_units else ""
        label = "RGB" if state.white is not None else f"{v.field}{units}"
        self.ax.set_title(f"{label} · {status} {size}")
        self.ax.figure.canvas.draw_idle()
        if pending and self.drag is None:
            self.timer.start()

    def key(self, event: Any) -> None:
        if not self._inside(event):
            return
        v = self.viewer
        # Leave Matplotlib's default home, fullscreen and history keys untouched.
        if event.key == "0":
            v.home()
        elif event.key in ("[", "]"):
            step = 1 if event.key == "]" else -1
            v.show_field(v.fields[(v.fields.index(v.field) + step) % len(v.fields)])
        elif event.key == "b" and v.view.transfer is not None:
            v.show_rgb()
        elif event.key == "t" and v._state.white is None and not v._state.shade:
            if v._state.limits is None:
                v.lock_colors()
            else:
                v.set_colormap(v._state.cmap, scale=v._state.scale)
