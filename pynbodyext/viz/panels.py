"""Compose detached scalar maps and inspect individual sightlines without reprojecting."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

import numpy as np

from pynbodyext.calculate import Observation
from pynbodyext.plot.image import ImageData, MapStyle, get_cmap
from pynbodyext.plot.image.cmaps import norm_from_stretch
from pynbodyext.plot.image.compose import as_map_style
from pynbodyext.util.camera import Camera

from .diagnostics import RayProfile, ray_profile
from .layers import Panel, _check_edges, _factor
from .tiles import TileWindow

_Style = str | dict[str, Any] | MapStyle
_Maps = Observation | TileWindow | Mapping[str, ImageData]


def _window_edges(window: TileWindow) -> tuple[np.ndarray, np.ndarray]:
    def subset(edge: Any, region: slice) -> np.ndarray:
        pixels = np.arange(region.start, region.stop, 1 << window.level)
        return np.asarray(edge)[np.append(pixels, region.stop)]

    rows, columns = window.region
    x, y = window.camera.edges
    return subset(x, columns), subset(y, rows)


def _maps(
    source: _Maps, fields: Sequence[str] | None, camera: Camera | None
) -> tuple[dict[str, ImageData], list[str], Camera | None]:
    if isinstance(source, (Observation, TileWindow)):
        registered = Camera.from_dict(source.camera) if isinstance(source, Observation) else source.camera
        if camera is not None and camera.to_dict() != registered.to_dict():
            raise ValueError("The requested camera differs from the recorded observation camera.")
        camera = registered
        images = dict(source.images)
        if not images and source.bands is not None:
            images = dict(source.bands)
    elif isinstance(source, Mapping):
        images = dict(source)
    else:
        raise TypeError("Supply a measured Observation, TileWindow or named mapping of ImageData.")
    if not all(isinstance(k, str) and k and isinstance(v, ImageData) for k, v in images.items()):
        raise TypeError("Supply named ImageData measurements.")
    names = list(images) if fields is None else list(fields)
    if isinstance(fields, str) or not names or len(set(names)) != len(names) or not set(names) <= images.keys():
        raise ValueError("Choose distinct measured panel fields.")
    if camera is not None:
        x, y = camera.edges
        edges = _window_edges(source) if isinstance(source, TileWindow) else (x, y)
        for name in names:
            _check_edges(images[name], edges, (x.units, y.units))
    return images, names, camera


def _convert(image: ImageData, unit: Any) -> ImageData:
    scale = _factor(image.units, unit, image.conversion_context)
    return image.with_data(image.data if scale == 1 else image.data * scale, units=unit)


def _colors(style: _Style | None, data: np.ndarray) -> tuple[Any, Any]:
    from matplotlib.colors import LogNorm

    spec = as_map_style(style)
    cmap = get_cmap(spec.cmap)
    if spec.bad is not None:
        bad: Any = spec.bad
        cmap = cmap.with_extremes(bad=bad)
    if spec.stretch == "hist":
        raise ValueError("Use an invertible stretch for a quantitative panel.")
    valid = data[np.isfinite(data)]
    if spec.norm is None:
        low, high = spec.limits(valid)
        if spec.stretch != "linear" and low == high:
            # FuncNorm captures the span when built. A later colour bar cannot repair a zero span.
            if spec.vmin is not None and spec.vmax is not None:
                raise ValueError("A stretched colour scale requires increasing limits.")
            pad = abs(low) * 0.1 or 0.1
            if spec.vmin is None:
                low -= pad
            if spec.vmax is None:
                high += pad
        return cmap, norm_from_stretch(spec.stretch, vmin=low, vmax=high)
    norm = deepcopy(spec.norm_for(valid))
    auto_low = spec.vmin is None and norm.vmin is None
    auto_high = spec.vmax is None and norm.vmax is None
    if isinstance(norm, LogNorm):
        valid = valid[valid > 0]
    if spec.percentiles is not None:
        norm.vmin, norm.vmax = spec.limits(valid)
    else:
        if spec.vmin is not None:
            norm.vmin = spec.vmin
        if spec.vmax is not None:
            norm.vmax = spec.vmax
        if isinstance(norm, LogNorm) and valid.size == 0 and (norm.vmin is None or norm.vmax is None):
            raise ValueError("A logarithmic scale requires positive samples or explicit limits.")
        norm.autoscale_None(valid)
    if norm.vmin is None or norm.vmax is None or not np.isfinite([norm.vmin, norm.vmax]).all():
        raise ValueError("Use finite colour limits.")
    if isinstance(norm, LogNorm) and norm.vmin <= 0:
        raise ValueError("A logarithmic scale requires positive limits.")
    if isinstance(norm, LogNorm) and norm.vmin == norm.vmax:
        # A constant field needs a drawable range. Never move an explicit bound.
        if auto_low:
            norm.vmin /= 1.1
        if auto_high:
            norm.vmax *= 1.1
    if norm.vmax < norm.vmin:
        raise ValueError("Use increasing colour limits.")
    return cmap, norm


@dataclass(frozen=True, eq=False)
class PanelGrid:
    """A Matplotlib figure with named measured panels. Index by field to add a layer."""

    figure: Any
    _panels: dict[str, Panel]
    _window: TileWindow | None

    def __getitem__(self, name: str) -> Panel:
        return self._panels[name]

    @property
    def axes(self) -> dict[str, Any]:
        """Return the axes of displayed fields, excluding colour bars."""
        return {k: p.ax for k, p in self._panels.items()}

    def link_ray(self, source: Any, *, field: str, pixel: tuple[int, int] | None = None, ax: Any = None) -> RayLink:
        """Link a measured source to the shared camera. Keep the link alive for interactive clicks.

        The source must correspond to these panels in the same physical frame.
        A detached observation does not contain its original volume. With no
        profile axes a separate figure is created. Supplying a pixel also
        draws the profile on non-interactive backends.
        """
        return RayLink(self, source, field=field, pixel=pixel, ax=ax)


class RayLink:
    """Link a local display pixel to one global detector_pixel. Call disconnect to stop listening."""

    def __init__(
        self, grid: PanelGrid, source: Any, *, field: str, pixel: tuple[int, int] | None = None, ax: Any = None
    ) -> None:
        from matplotlib.patheffects import withStroke

        camera = next(iter(grid._panels.values())).camera
        if camera is None:
            raise ValueError("Linking detector pixels requires a camera.")
        if not isinstance(field, str) or not field:
            raise ValueError("Supply one source field name.")
        if ax in grid.axes.values():
            raise ValueError("Use separate axes for the ray profile.")
        self._camera = camera
        self._grid = grid
        self._source = source
        self._field = field
        initial = None if pixel is None else self._trace(pixel)
        if ax is None:
            import matplotlib.pyplot as plt

            _, ax = plt.subplots()
        self.ax = ax
        self.pixel: tuple[int, int] | None = None
        self.detector_pixel: tuple[int, int] | None = None
        self.profile: RayProfile | None = None
        (self._line,) = ax.plot([], [], marker="o", ms=3)
        ax.set_xlabel("Distance from near plane [kpc]")
        self._marks = {
            key: axis.plot([], [], marker="+", color="white", ms=11, mew=1.5, zorder=10)[0]
            for key, axis in grid.axes.items()
        }
        for marker in self._marks.values():
            marker.set_path_effects([withStroke(linewidth=3, foreground="black")])
        if pixel is not None and initial is not None:
            self._update(pixel, initial)
        self._connection = grid.figure.canvas.mpl_connect("button_press_event", self._click)

    def _click(self, event: Any) -> None:
        if event.button != 1 or event.xdata is None or event.ydata is None:
            return
        for panel in self._grid._panels.values():
            if panel.ax is event.inaxes:
                assert panel.image.x_edges is not None and panel.image.y_edges is not None
                x = int(np.searchsorted(panel.image.x_edges, event.xdata, side="right")) - 1
                y = int(np.searchsorted(panel.image.y_edges, event.ydata, side="right")) - 1
                ny, nx = panel.image.shape
                if 0 <= x < nx and 0 <= y < ny:
                    if self._camera.projection == "fisheye" and not self._camera.valid_pixels[self._global((x, y))]:
                        return
                    self.select((x, y))
                return

    def _global(self, pixel: tuple[int, int]) -> tuple[int, int]:
        window = self._grid._window
        return pixel if window is None else window.pixel(*pixel)

    def _trace(self, pixel: tuple[int, int]) -> RayProfile:
        return ray_profile(self._source, self._camera, pixel=self._global(pixel), fields=(self._field,))

    def _update(self, pixel: tuple[int, int], profile: RayProfile) -> None:
        detector = self._global(pixel)
        self.pixel, self.detector_pixel, self.profile = pixel, detector, profile
        x, y = detector
        u, v = self._camera.edges
        for key, marker in self._marks.items():
            image = self._grid[key].image
            dx = _factor(u.units, image.x_units, image.conversion_context)
            dy = _factor(v.units, image.y_units, image.conversion_context)
            marker.set_data([0.5 * (u[x] + u[x + 1]) * dx], [0.5 * (v[y] + v[y + 1]) * dy])
        values = profile.samples[self._field]
        self._line.set_data(np.asarray(profile.depth), np.asarray(values))
        self.ax.set_ylabel(f"{self._field} [{values.units}]")
        self.ax.set_title(f"Pixel ({x}, {y})")
        self.ax.relim()
        self.ax.autoscale_view()
        self.ax.set_xlim(0, self._camera.depth)
        self._grid.figure.canvas.draw_idle()
        if self.ax.figure is not self._grid.figure:
            self.ax.figure.canvas.draw_idle()

    def select(self, pixel: tuple[int, int]) -> RayProfile:
        """Trace a local (x, y) pixel and show its global detector ray's midpoint samples."""
        profile = self._trace(pixel)
        self._update(pixel, profile)
        return profile

    def disconnect(self) -> None:
        """Stop handling mouse events. Explicit select calls remain available."""
        self._grid.figure.canvas.mpl_disconnect(self._connection)


def panels(
    source: _Maps,
    *,
    fields: Sequence[str] | None = None,
    camera: Camera | None = None,
    ncols: int | None = None,
    figsize: tuple[float, float] | None = None,
    axes: Mapping[str, Any] | None = None,
    style: _Style | None = None,
    styles: Mapping[str, _Style] | None = None,
    shared: bool = False,
    unit: Any = None,
    colorbar: bool = True,
) -> PanelGrid:
    """Draw measured maps, optionally using one common colour scale and bar.

    Supply an Observation, TileWindow or named images. Additional fields remain available
    as layers. For bare images, a camera asserts their registration and enables
    world markers and pixel queries. Choose ncols and figsize for an automatic
    grid or pass existing named axes in one figure. A style is a colour map,
    MapStyle or dictionary of its arguments. Per-field styles override style
    on independent panels. Shared panels convert values to the first map's
    unit unless unit is supplied. Display conversions leave the input intact.

    Examples
    --------
    >>> grid = panels(obs, fields=["column", "temperature"], styles={"column": {"norm": "log"}})  # doctest: +SKIP
    >>> grid["column"].scalebar("2 kpc")  # doctest: +SKIP
    """
    images, names, camera = _maps(source, fields, camera)
    if styles and (shared or not set(styles) <= set(names)):
        raise ValueError("Use one common style for shared panels or per-field styles for displayed fields.")
    if unit is None and shared:
        unit = images[names[0]].units
    visible = {k: _convert(images[k], unit) if shared or unit is not None else images[k] for k in names}
    if shared:
        colors = _colors(style, np.concatenate([img.data.ravel() for img in visible.values()]))
        options = dict.fromkeys(names, colors)
    else:
        options = {k: _colors((styles or {}).get(k, style), v.data) for k, v in visible.items()}
    if axes is None:
        import matplotlib.pyplot as plt

        cols = min(3, len(names)) if ncols is None else ncols
        if isinstance(cols, bool) or not isinstance(cols, int) or not 1 <= cols <= len(names):
            raise ValueError("Choose a positive number of columns no greater than the number of fields.")
        rows = (len(names) + cols - 1) // cols
        fig, axs = plt.subplots(
            rows, cols, figsize=figsize or (4.5 * cols, 4 * rows), squeeze=False, layout="constrained"
        )
        axes = dict(zip(names, axs.ravel()[: len(names)], strict=True))
        for unused in axs.ravel()[len(names) :]:
            unused.remove()
    else:
        if ncols is not None or figsize is not None or set(axes) != set(names):
            raise ValueError("Supply either matching named axes or automatic layout options.")
        fig = axes[names[0]].figure
        if len(set(axes.values())) != len(names) or any(ax.figure is not fig for ax in axes.values()):
            raise ValueError("Use distinct axes in the same figure.")
    drawn = {}
    for name, image in visible.items():
        ax = axes[name]
        cmap, norm = options[name]
        # Pixel-indexed images have centres at 0.5, 1.5, ... in the image adapter.
        extra: dict[str, Any] = {} if image.extent is not None else {"extent": (0, image.shape[1], 0, image.shape[0])}
        artist = image.display.draw(ax=ax, norm=norm, cmap=cmap, aspect="equal", **extra)
        ax.set_title(name)
        # Resolve pcolormesh's deferred limits before freezing the viewport for layers.
        if not image.uniform:
            ax.autoscale_view()
        ax.set_autoscale_on(False)
        drawn[name] = Panel(ax, artist, image, camera, images)
        if colorbar and (not shared or name == names[0]):
            label = "" if image.units is None else str(image.units)
            fig.colorbar(artist, ax=list(axes.values()) if shared else ax, label=label, shrink=0.85)
    return PanelGrid(fig, drawn, source if isinstance(source, TileWindow) else None)
