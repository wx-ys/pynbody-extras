"""Validate registered maps, delegate drawing and explicitly link detector rays."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from pynbodyext.calculate.store.measurements import Measurement
from pynbodyext.imaging.registration import check_edges, factor
from pynbodyext.plot.panels import PanelGrid as ImageGrid, Partition
from pynbodyext.plot.panels.layout import _draw_selected, _PanelFactory, select_fields
from pynbodyext.plot.panels.partition import _partition_selected
from pynbodyext.util.camera import Camera

from .layers import Panel, definition, detector_images

if TYPE_CHECKING:
    from collections.abc import Sequence

    from matplotlib.axes import Axes
    from numpy.typing import ArrayLike

    from pynbodyext.calculate import Observation
    from pynbodyext.imaging.image import ImageData, RGBImage
    from pynbodyext.plot.panels.regions import Template
    from pynbodyext.plot.panels.scales import Style

    from .diagnostics import RayProfile
    from .tiles import TileWindow

    _Maps = Observation | TileWindow | Mapping[str, ImageData | RGBImage]


def _tile(source: _Maps) -> TileWindow | None:
    """Ordinary image mappings and observations never need the tile reader."""
    if isinstance(source, Mapping):
        return None
    from .tiles import TileWindow

    return source if isinstance(source, TileWindow) else None


def _observation(source: _Maps) -> Observation | None:
    """Only a typed measurement can carry an observation recipe."""
    if not isinstance(source, Measurement):
        return None
    from pynbodyext.calculate import Observation

    return source if isinstance(source, Observation) else None


def _window_edges(window: TileWindow) -> tuple[np.ndarray, np.ndarray]:
    def subset(edge: Any, region: slice) -> np.ndarray:
        pixels = np.arange(region.start, region.stop, 1 << window.level)
        return np.asarray(edge)[np.append(pixels, region.stop)]

    rows, columns = window.region
    x, y = window.camera.edges
    return subset(x, columns), subset(y, rows)


def _maps(
    source: _Maps, fields: Sequence[str] | Mapping[str, str] | None, camera: Camera | None
) -> tuple[Mapping[str, ImageData | RGBImage], dict[str, str], _PanelFactory[Panel]]:
    images: Mapping[str, ImageData | RGBImage]
    observation = _observation(source)
    window = _tile(source)
    recorded = observation if observation is not None else window
    if recorded is not None:
        if observation is not None:
            registered = Camera.from_dict(observation.camera)
        else:
            assert window is not None
            registered = window.camera
        if camera is not None and camera.to_dict() != registered.to_dict():
            raise ValueError("The requested camera differs from the recorded observation camera.")
        camera = registered
        images = detector_images(recorded)
        if fields is None and recorded.images:
            fields = tuple(recorded.images)
    elif isinstance(source, Mapping):
        images = dict(source)
    else:
        raise TypeError("Supply a measured Observation, TileWindow or named mapping of ImageData or RGBImage.")
    selected = select_fields(images, fields)
    names = dict.fromkeys(selected.values())
    if camera is not None:
        x, y = camera.edges
        edges = _window_edges(window) if window is not None else (x, y)
        for name in names:
            check_edges(images[name], edges, (x.units, y.units))
    definitions = {name: definition(observation, name) for name in names} if observation is not None else {}

    def panel(
        ax: Any, artist: Any, image: ImageData | RGBImage, field: str, layers: Mapping[str, ImageData | RGBImage]
    ) -> Panel:
        return Panel(ax, artist, image, field, layers, camera=camera, _definition=definitions.get(field))

    return images, selected, panel


def partition(
    source: _Maps,
    *,
    regions: Template | None = None,
    labels: ArrayLike | None = None,
    fields: Sequence[str] | Mapping[str, str] | None = None,
    camera: Camera | None = None,
    ax: Axes | None = None,
    figsize: tuple[float, float] | None = None,
    style: Style | None = None,
    styles: Mapping[str, Style] | None = None,
    shared: bool = False,
    scale_groups: Sequence[Sequence[str]] | None = None,
    unit: Any = None,
    units: Mapping[str, Any] | None = None,
) -> Partition[Panel]:
    """Display different registered maps in separate regions of a single detector.

    Parameters
    ----------
    source : Observation, TileWindow or mapping
        Registered measured images in [y, x] order.
    regions : Template | None, optional
        Named template rows read from top to bottom. Choose this or labels.
    labels : ArrayLike | None, optional
        Full-resolution panel IDs in [y, x] order.
    fields : sequence or mapping, optional
        Field names or panel IDs mapped to field names.
    camera : Camera, optional
        Explicit registration for bare maps. Observations retain their own
        detector.
    ax : Axes, optional
        Existing Matplotlib axes. Omit to create axes.
    figsize : tuple[float, float] | None, optional
        Figure dimensions in inches.
    style : Style | None, optional
        Common image drawing options.
    styles : Mapping[str, Style] | None, optional
        Per-panel settings keyed by panel ID.
    shared : bool, default False
        Share a scale across all compatible panels.
    scale_groups : Sequence[Sequence[str]] | None, optional
        Separate sets of panel IDs sharing limits and normalization.
    unit : Unit or str, optional
        Target display unit for compatible layers.
    units : Mapping[str, Any] | None, optional
        Per-panel display units by ID.

    Returns
    -------
    Partition
        Matplotlib layers keyed by panel ID, sharing one detector.

    See Also
    --------
    panels : Show each map on separate axes.

    Notes
    -----
    Use regions=["ab", "aa"] for a template read from the top, or labels
    for a full-resolution array of layer IDs in [y, x] order. Pass a measured
    observation, tile window or named images in the same frame. A camera on
    bare images asserts that registration. Index the result by ID for a Panel
    with the recorded camera. No new rays are traced.

    Examples
    --------
    Use two maps on the same four pixels.

    >>> from pynbodyext import viz
    >>> a = viz.image([[1, 2], [3, 4]])
    >>> p = viz.partition({"a": a, "b": a}, regions=["ab", "aa"])
    >>> assert p["a"].ax is p["b"].ax
    """
    return _partition_selected(
        *_maps(source, fields, camera),
        regions=regions,
        labels=labels,
        ax=ax,
        figsize=figsize,
        style=style,
        styles=styles,
        shared=shared,
        scale_groups=scale_groups,
        unit=unit,
        units=units,
    )


@dataclass(frozen=True, eq=False)
class PanelGrid(ImageGrid[Panel]):
    """Named camera-aware panels with optional tiled detector registration.

    Attributes
    ----------
    figure : Figure
        Matplotlib figure containing these panels.
    _panels : dict of Panel
        One entry per display ID.
    colorbars : dict[str, Any]
        Matplotlib colour bars keyed by panel ID.
    _window : TileWindow | None
        Original tile selection for mapping local pixels back to the detector.

    See Also
    --------
    panels : Attach a detector to registered measurements.

    Notes
    -----
    Use panel IDs to look up axes and layers. The original camera and optional tile
    window determine how a screen pixel corresponds to a measured ray.

    Examples
    --------
    Display a single measured array without a colour bar.

    >>> from pynbodyext import viz
    >>> g = viz.panels({"a": viz.image([[1.0, 3.0]])}, colorbar=False)
    >>> assert g.axes["a"] is g["a"].ax
    """

    _window: TileWindow | None

    def link_ray(self, source: Any, *, field: str, pixel: tuple[int, int] | None = None, ax: Any = None) -> RayLink:
        """Link a measured source to the shared camera.

        Keep the link alive for interactive clicks.

        The source must correspond to these panels in the same physical frame.
        A detached observation does not contain its original volume. With no
        profile axes a separate figure is created. Supplying a pixel also
        draws the profile on non-interactive backends.
        """
        return RayLink(self, source, field=field, pixel=pixel, ax=ax)


class RayLink:
    """Link a local display pixel to one global detector_pixel.

    Call disconnect to stop listening.

    Parameters
    ----------
    grid : PanelGrid
        Panels sharing the measured detector.
    source : measured source
        Physical volume in the camera frame, or its Scene adapter.
    field : str
        Scalar field to inspect in the measured volume.
    pixel : tuple[int, int] | None, optional
        Initial local display index (x, y), converted to a global detector pixel.
    ax : Axes, optional
        Existing Matplotlib axes. Omit to create axes.

    Returns
    -------
    RayLink
        Live callback handle with the selected pixel and physical profile.

    See Also
    --------
    ray_profile : Inspect the same physical path without a canvas.

    Notes
    -----
    Use PanelGrid.link_ray on a registered detector. The source and camera must
    match. Clicks retrace the ray through the source, even on a subsampled tile
    window. Call disconnect when finished.

    Examples
    --------
    Let request include column and let volume hold two layers with rho of 1 and 3
    along the viewing axis.

    >>> from pynbodyext import viz
    >>> import numpy as np
    >>> g = viz.panels(viz.scene(volume).observe(request), fields=["column"])
    >>> ray = g.link_ray(volume, field="rho", pixel=(0, 0))
    >>> assert np.allclose(ray.profile.samples["rho"], [1, 3])
    >>> ray.disconnect()
    """

    def __init__(
        self, grid: PanelGrid, source: Any, *, field: str, pixel: tuple[int, int] | None = None, ax: Any = None
    ) -> None:
        from matplotlib.patheffects import withStroke

        camera = next(iter(grid._panels.values())).camera
        if camera is None:
            raise ValueError("Linking detector pixels requires a camera.")
        if not isinstance(field, str) or not field:
            raise ValueError("Supply one source field name.")
        if ax in grid.axes.values() or any(ax is bar.ax for bar in grid.colorbars.values()):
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
        from .diagnostics import ray_profile

        return ray_profile(self._source, self._camera, pixel=self._global(pixel), fields=(self._field,))

    def _update(self, pixel: tuple[int, int], profile: RayProfile) -> None:
        detector = self._global(pixel)
        self.pixel, self.detector_pixel, self.profile = pixel, detector, profile
        x, y = detector
        u, v = self._camera.edges
        for key, marker in self._marks.items():
            image = self._grid[key].image
            dx = factor(u.units, image.x_units, image.conversion_context)
            dy = factor(v.units, image.y_units, image.conversion_context)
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
        """Stop handling mouse events.

        Explicit select calls remain available.
        """
        self._grid.figure.canvas.mpl_disconnect(self._connection)


def panels(
    source: _Maps,
    *,
    fields: Sequence[str] | Mapping[str, str] | None = None,
    camera: Camera | None = None,
    ncols: int | None = None,
    figsize: tuple[float, float] | None = None,
    axes: Mapping[str, Axes] | None = None,
    mosaic: str | Sequence[Sequence[str]] | None = None,
    gridspec_kw: Mapping[str, Any] | None = None,
    cbar_axes: Mapping[str, str | Axes] | None = None,
    style: Style | None = None,
    styles: Mapping[str, Style] | None = None,
    shared: bool = False,
    scale_groups: Sequence[Sequence[str]] | None = None,
    unit: Any = None,
    units: Mapping[str, Any] | None = None,
    colorbar: bool = True,
) -> PanelGrid:
    """Draw an observation, a measured tile window or a mapping of images.

    Parameters
    ----------
    source : Observation, TileWindow or mapping
        Registered measured images in [y, x] order.
    fields : sequence or mapping, optional
        Field names or panel IDs mapped to field names.
    camera : Camera, optional
        Explicit registration for bare maps. Observations retain their own
        detector.
    ncols : int | None, optional
        Columns for the regular layout.
    figsize : tuple[float, float] | None, optional
        Figure dimensions in inches.
    axes : Mapping[str, Axes] | None, optional
        Existing Matplotlib axes by panel ID.
    mosaic : str | Sequence[Sequence[str]] | None, optional
        Named layout as rows of panel IDs.
    gridspec_kw : Mapping[str, Any] | None, optional
        Matplotlib grid layout settings for automatic layouts.
    cbar_axes : Mapping[str, str | Axes] | None, optional
        Named slots or caller-owned colour-bar axes by panel ID.
    style : Style | None, optional
        Common image drawing options.
    styles : Mapping[str, Style] | None, optional
        Per-panel settings keyed by panel ID.
    shared : bool, default False
        Share a scale across all compatible panels.
    scale_groups : Sequence[Sequence[str]] | None, optional
        Separate sets of panel IDs sharing limits and normalization.
    unit : Unit or str, optional
        Target display unit for compatible layers.
    units : Mapping[str, Any] | None, optional
        Per-panel display units by ID.
    colorbar : bool, default True
        Add colour bars for scalar images.

    Returns
    -------
    PanelGrid
        Matplotlib panels by ID with their measured images and available camera
        registration.

    See Also
    --------
    partition : Split one detector into registered regions.

    Notes
    -----
    Use a sequence of field names or a mapping from panel IDs to fields.
    A camera supplied with bare images asserts their registration. Display
    groups use panel IDs. Specify styles or units by any member ID, or use
    shared=True for a single group. Choose a regular grid (ncols), a
    named mosaic or native axes. Pass gridspec_kw to either automatic
    layout. Map a panel ID to a named slot or a caller-owned colour-bar
    axis with cbar_axes. Other drawing options follow
    pynbodyext.plot.panels.draw. No new rays are traced by drawing.

    Use measured pixels for numerical work. Rescaling the display does not improve
    spatial resolution.

    Examples
    --------
    Use volume and request for a three-column, two-row detector with a map named
    column.

    >>> from pynbodyext import viz
    >>> obs = viz.scene(volume).observe(request)
    >>> p = viz.panels(obs, fields=["column"])
    >>> assert p["column"].image.data.shape == (2, 3)
    """
    figure, drawn, bars = _draw_selected(
        *_maps(source, fields, camera),
        ncols=ncols,
        figsize=figsize,
        axes=axes,
        mosaic=mosaic,
        gridspec_kw=gridspec_kw,
        cbar_axes=cbar_axes,
        style=style,
        styles=styles,
        shared=shared,
        scale_groups=scale_groups,
        unit=unit,
        units=units,
        colorbar=colorbar,
    )
    return PanelGrid(figure, drawn, bars, _tile(source))
