"""Resolve field selections and draw each panel on caller-owned or automatic axes."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Generic, TypeVar

from pynbodyext.imaging.image import ImageData, RGBImage

from .colorbars import bar_targets, draw_colorbars
from .geometry import make_axes
from .layers import Panel, draw_artist
from .scales import fit_scales

if TYPE_CHECKING:
    from collections.abc import Sequence

    from matplotlib.axes import Axes
    from matplotlib.patches import ConnectionPatch, Patch

    from .scales import Style

_P = TypeVar("_P", bound=Panel)
_PanelFactory = Callable[[Any, Any, ImageData | RGBImage, str, Mapping[str, ImageData | RGBImage]], _P]


@dataclass(frozen=True, eq=False)
class PanelGrid(Generic[_P]):
    """Group named Matplotlib panels and colour bars by display ID.

    Attributes
    ----------
    figure : Figure
        Matplotlib figure containing these panels.
    _panels : dict of Panel
        One entry per display ID.
    colorbars : dict[str, Any]
        Matplotlib colour bars keyed by panel ID.

    See Also
    --------
    draw : Build a layout from registered images.

    Notes
    -----
    Panel IDs identify axes separately from field names. Multiple IDs may display
    one field. A shared bar is available under every member ID and its axes are
    excluded from the panel axes mapping.

    Examples
    --------
    Show the same scalar image twice with one common scale.

    >>> from pynbodyext.plot.panels import PanelGrid
    >>> from pynbodyext.plot.panels import draw
    >>> g = draw({"a": image, "b": image}, shared=True)
    >>> assert isinstance(g, PanelGrid) and g.colorbars["a"] is g.colorbars["b"]
    """

    figure: Any
    _panels: dict[str, _P]
    colorbars: dict[str, Any]

    def __getitem__(self, name: str) -> _P:
        """Return the panel registered under the requested display ID."""
        return self._panels[name]

    @property
    def axes(self) -> dict[str, Any]:
        """Return the axes of displayed panels, excluding colour bars and insets."""
        return {k: p.ax for k, p in self._panels.items()}

    def connect(
        self, first: Patch, second: Patch, *, mode: str | None = None, **kwargs: Any
    ) -> tuple[ConnectionPatch, ConnectionPatch]:
        """Connect facing rectangle corners or external circle tangents across two panels.

        Mode is inferred from the marks or specified as "corners" or "tangent".
        Pass ConnectionPatch styling keywords. Remove either returned artist
        with its remove() method.
        """
        from .connections import connect

        return connect(self.axes, first, second, mode=mode, **kwargs)


def select_fields(
    images: Mapping[str, ImageData | RGBImage], fields: Sequence[str] | Mapping[str, str] | None
) -> dict[str, str]:
    """Return panel IDs and their source fields in layout order."""
    if not isinstance(images, Mapping) or not all(
        isinstance(k, str) and k and isinstance(v, (ImageData, RGBImage)) for k, v in images.items()
    ):
        raise TypeError("Supply named ImageData or RGBImage measurements.")
    if isinstance(fields, Mapping):
        selected = dict(fields)
    else:
        if isinstance(fields, str) or (fields is not None and len(set(fields)) != len(fields)):
            raise ValueError("Choose distinct field names or a mapping of panel IDs to fields.")
        selected = {k: k for k in (images if fields is None else fields)}
    if not selected or not all(isinstance(k, str) and k and field in images for k, field in selected.items()):
        raise ValueError("Choose nonempty panel IDs and available measured fields.")
    return selected


def draw(
    images: Mapping[str, ImageData | RGBImage],
    *,
    fields: Sequence[str] | Mapping[str, str] | None = None,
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
) -> PanelGrid[Panel]:
    """Draw measured images without a simulation or calculator.

    Parameters
    ----------
    images : Mapping[str, ImageData | RGBImage]
        Registered scalar or RGB images keyed by field name.
    fields : sequence or mapping, optional
        Field names or a mapping from panel IDs to measured field names.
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
        Matplotlib figure, panel artists and optional colour bars keyed by
        display ID.

    See Also
    --------
    partition : Compare registered fields within one detector.

    Notes
    -----
    Pass fields as a sequence or a mapping from panel IDs to image names.
    Omitted images remain available for contours and vectors. Choose one
    layout using ncols, a Matplotlib mosaic or caller-owned axes in one figure.
    A repeated mosaic label spans a rectangle. Use '.' for a blank cell.
    Pass gridspec_kw to either automatic layout. Explicit outer margins turn
    off constrained layout. With axes, configure the figure yourself.

    RGBImage panels keep their supplied colours. Only scalar panels participate
    in scale groups, colour bars and value-unit conversion.
    Each scale group lists panel IDs and uses the first member's value unit and conversion context by
    default. Ungrouped panels have independent scales. Use shared=True for one
    group containing all scalar panels. A styles or units entry keyed by any member
    overrides style or unit for that group.

    Map a group member to a named colour-bar slot with cbar_axes. With axes,
    the target can also be a separate Matplotlib Axes. Wide slots produce
    horizontal bars. Unassigned groups use automatic bars. The mosaic or
    axes keys must match the selected panel IDs plus all named bar slots.

    Scalar panels can share a scale only after unit conversion. A precoloured RGB
    layer carries no scalar normalization. Plotting does not recompute an
    observation.

    Examples
    --------
    Use a scalar image in K and its unit-preserving box average.

    >>> from pynbodyext.plot.panels import draw
    >>> g = draw({"raw": image, "smooth": image.process.smooth.box(size=3)}, ncols=2, shared=True)
    >>> assert g["raw"].artist.norm is g["smooth"].artist.norm
    """
    return PanelGrid(
        *_draw_selected(
            images,
            select_fields(images, fields),
            Panel,
            axes=axes,
            ncols=ncols,
            figsize=figsize,
            mosaic=mosaic,
            gridspec_kw=gridspec_kw,
            colorbar=colorbar,
            cbar_axes=cbar_axes,
            style=style,
            styles=styles,
            shared=shared,
            scale_groups=scale_groups,
            unit=unit,
            units=units,
        )
    )


def _draw_selected(
    images: Mapping[str, ImageData | RGBImage],
    selection: Mapping[str, str],
    panel: _PanelFactory[_P],
    *,
    colorbar: bool,
    cbar_axes: Mapping[str, str | Axes] | None,
    axes: Mapping[str, Axes] | None,
    ncols: int | None,
    figsize: tuple[float, float] | None,
    mosaic: str | Sequence[Sequence[str]] | None,
    gridspec_kw: Mapping[str, Any] | None,
    **scaling: Any,
) -> tuple[Any, dict[str, _P], dict[str, Any]]:
    """Draw one validated selection and construct each final panel at its artist."""
    scalar = {k: image for k, field in selection.items() if isinstance(image := images[field], ImageData)}
    scales = fit_scales(scalar, **scaling)
    targets = bar_targets(scales, colorbar, cbar_axes)
    fig, panel_axes, dedicated = make_axes(
        list(selection),
        axes=axes,
        ncols=ncols,
        figsize=figsize,
        mosaic=mosaic,
        gridspec_kw=gridspec_kw,
        targets=targets,
    )
    by_id = {k: scale for scale in scales for k in scale.images}
    drawn = {}
    for name, field in selection.items():
        ax = panel_axes[name]
        image = images[field]
        if isinstance(image, RGBImage):
            artist = draw_artist(ax, image)
        else:
            scale = by_id[name]
            image = scale.images[name]
            artist = draw_artist(ax, image, scale.cmap, scale.norm)
        if not ax.get_title():
            ax.set_title(name)
        drawn[name] = panel(ax, artist, image, field, images)

    bars = draw_colorbars(fig, drawn, scales, dedicated) if colorbar else {}
    return fig, drawn, bars
