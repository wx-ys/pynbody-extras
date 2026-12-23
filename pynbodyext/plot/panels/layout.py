"""Resolve field selections and draw each panel on caller-owned or automatic axes."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Generic, TypeVar

from pynbodyext.plot.image import ImageData

from .layers import Panel, draw_artist
from .scales import fit_scales

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .scales import Style

_P = TypeVar("_P", bound=Panel)


@dataclass(frozen=True, eq=False)
class PanelGrid(Generic[_P]):
    """Named Matplotlib panels. Shared colour bars are indexed by every participating ID."""

    figure: Any
    _panels: dict[str, _P]
    colorbars: dict[str, Any]

    def __getitem__(self, name: str) -> _P:
        return self._panels[name]

    @property
    def axes(self) -> dict[str, Any]:
        """Return the axes of displayed panels, excluding colour bars and insets."""
        return {k: p.ax for k, p in self._panels.items()}


def select_fields(images: Mapping[str, ImageData], fields: Sequence[str] | Mapping[str, str] | None) -> dict[str, str]:
    """Return panel IDs and their source fields in layout order."""
    if not isinstance(images, Mapping) or not all(
        isinstance(k, str) and k and isinstance(v, ImageData) for k, v in images.items()
    ):
        raise TypeError("Supply named ImageData measurements.")
    if isinstance(fields, Mapping):
        selected = dict(fields)
    else:
        if isinstance(fields, str) or (fields is not None and len(set(fields)) != len(fields)):
            raise ValueError("Choose distinct field names or a mapping of panel IDs to fields.")
        selected = {k: k for k in (images if fields is None else fields)}
    if not selected or not all(isinstance(k, str) and k and field in images for k, field in selected.items()):
        raise ValueError("Choose nonempty panel IDs and available measured fields.")
    return selected


def _layout(
    names: list[str], axes: Mapping[str, Any] | None, ncols: int | None, figsize: tuple[float, float] | None
) -> tuple[Any, Mapping[str, Any]]:
    if axes is not None:
        if ncols is not None or figsize is not None or set(axes) != set(names):
            raise ValueError("Supply either matching named axes or automatic layout options.")
        fig = axes[names[0]].figure
        if len(set(axes.values())) != len(names) or any(ax.figure is not fig for ax in axes.values()):
            raise ValueError("Use distinct axes in the same figure.")
        return fig, axes

    import matplotlib.pyplot as plt

    cols = min(3, len(names)) if ncols is None else ncols
    if isinstance(cols, bool) or not isinstance(cols, int) or not 1 <= cols <= len(names):
        raise ValueError("Choose a positive number of columns no greater than the number of panels.")
    rows = (len(names) + cols - 1) // cols
    fig, axs = plt.subplots(rows, cols, figsize=figsize or (4.5 * cols, 4 * rows), squeeze=False, layout="constrained")
    for unused in axs.ravel()[len(names) :]:
        unused.remove()
    return fig, dict(zip(names, axs.ravel()[: len(names)], strict=True))


def draw(
    images: Mapping[str, ImageData],
    *,
    fields: Sequence[str] | Mapping[str, str] | None = None,
    ncols: int | None = None,
    figsize: tuple[float, float] | None = None,
    axes: Mapping[str, Any] | None = None,
    style: Style | None = None,
    styles: Mapping[str, Style] | None = None,
    shared: bool = False,
    scale_groups: Sequence[Sequence[str]] | None = None,
    unit: Any = None,
    units: Mapping[str, Any] | None = None,
    colorbar: bool = True,
) -> PanelGrid[Panel]:
    """Draw measured images without a simulation or calculator.

    Pass fields as a sequence or a mapping from panel IDs to image names.
    Omitted images remain available for contours and vectors. Supply distinct
    named axes in one figure or use ncols and figsize. Each scale group lists
    panel IDs and uses the first member's value unit and conversion context by
    default. Ungrouped panels have independent scales. Use shared=True for one
    group containing all panels. A styles or units entry keyed by any member
    overrides style or unit for that group.
    """
    selection = select_fields(images, fields)
    scales = fit_scales(
        {k: images[field] for k, field in selection.items()},
        style=style,
        styles=styles,
        shared=shared,
        scale_groups=scale_groups,
        unit=unit,
        units=units,
    )
    fig, axes = _layout(list(selection), axes, ncols, figsize)
    by_id = {k: scale for scale in scales for k in scale.images}
    drawn = {}
    for name, field in selection.items():
        scale = by_id[name]
        image = scale.images[name]
        ax = axes[name]
        artist = draw_artist(ax, image, scale.cmap, scale.norm)
        if not ax.get_title():
            ax.set_title(name)
        drawn[name] = Panel(ax, artist, image, field, images)

    bars: dict[str, Any] = {}
    if colorbar:
        for scale in scales:
            first = next(iter(scale.images))
            bar = scale.colorbar(fig, axes, drawn[first].artist)
            bars.update(dict.fromkeys(scale.images, bar))
    return PanelGrid(fig, drawn, bars)
