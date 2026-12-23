"""Bind one Matplotlib colour bar to each fitted scale, independently of panel layout."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from .geometry import check_native
from .insets import place_inset

if TYPE_CHECKING:
    from collections.abc import Sequence

    from matplotlib.axes import Axes
    from matplotlib.colorbar import Colorbar

    from .insets import Region
    from .layers import Panel
    from .scales import Scale


def colorbar(
    artist: Any, *, bounds: Region | None = None, cax: Axes | None = None, location: str = "top", **kwargs: Any
) -> Colorbar:
    """Bind a drawn scalar artist to an inset or a dedicated Matplotlib axes.

    Parameters
    ----------
    artist : Scalar Matplotlib artist
        Image, mesh or other drawn scalar artist owning the norm and colour map.
    bounds : Region | None, optional
        Axes-relative left, bottom, width and height. Choose this or cax.
    cax : Axes | None, optional
        Dedicated axes to host the colour bar.
    location : str, default 'top'
        Side determining the orientation and tick placement.
    **kwargs : keyword arguments
        Matplotlib colour-bar options such as label or ticks.

    Returns
    -------
    Colorbar
        Bar linked to the supplied scalar artist. The figure gains an inset axes
        when bounds are used.

    See Also
    --------
    draw : Set up shared colour bars during grid creation.

    Notes
    -----
    Supply (left, bottom, width, height) in parent axes fractions or an
    independent cax. Location sets the orientation and tick side. Other
    keywords such as ticks, extend and label go to Figure.colorbar.

    Inset dimensions are fractions of the parent axes. Tick labels track the
    artist's physical scale. An RGB layer has no independent scalar scale.

    Examples
    --------
    Attach an inset bar to an already measured scalar image.

    >>> from pynbodyext.plot.panels import colorbar
    >>> a = image.display.draw()
    >>> b = colorbar(a, bounds=(0.2, 0.85, 0.6, 0.05))
    >>> assert b.mappable is a and b.orientation == "horizontal"
    """
    from matplotlib.image import AxesImage

    if isinstance(artist, AxesImage) and (array := artist.get_array()) is not None and array.ndim == 3:
        raise ValueError("RGB images have no scalar colour scale.")
    if (bounds is None) == (cax is None):
        raise ValueError("Choose either bounds or cax for the colour bar.")
    if location not in ("left", "right", "top", "bottom"):
        raise ValueError("Choose a colour-bar location of left, right, top or bottom.")
    if kwargs.get("extend") not in (None, "neither", "min", "max", "both"):
        raise ValueError("Choose a colour-bar extension of neither, min, max or both.")
    parent = artist.axes
    if cax is not None:
        check_native({"parent": parent}, {"bar": cax})
    previous = artist.colorbar
    connection = getattr(artist, "colorbar_cid", None)
    target = cax if cax is not None else place_inset(parent, bounds)
    try:
        return parent.figure.colorbar(artist, cax=target, location=location, **kwargs)
    except Exception:
        # Matplotlib connects the mappable before validating all options.
        # A dangling callback on an unfinished bar breaks later set_clim calls.
        if artist.colorbar is not previous:
            artist.callbacks.disconnect(artist.colorbar_cid)
            artist.colorbar, artist.colorbar_cid = previous, connection
        if cax is None:
            target.remove()
        raise


def bar_targets(
    scales: Sequence[Scale], colorbar: bool, cbar_axes: Mapping[str, str | Axes] | None
) -> dict[str, str | Axes]:
    """Allow any group member to identify the bar, then key it by the first member."""
    if cbar_axes is None:
        return {}
    if not isinstance(cbar_axes, Mapping) or (cbar_axes and not colorbar):
        raise ValueError("Supply a cbar_axes mapping only with colour bars enabled.")
    owner = {name: next(iter(scale.images)) for scale in scales for name in scale.images}
    targets: dict[str, str | Axes] = {}
    for name, slot in cbar_axes.items():
        if name not in owner:
            raise ValueError(f"Unknown panel ID in cbar_axes: {name!r}.")
        first = owner[name]
        if first in targets and targets[first] != slot:
            raise ValueError("Each scale group must use one colour-bar axis.")
        if first not in targets and slot in targets.values():
            raise ValueError("Different scale groups need distinct colour-bar axes.")
        targets[first] = slot
    return targets


def draw_colorbars(
    figure: Any, panels: Mapping[str, Panel], scales: Sequence[Scale], dedicated: Mapping[str, Axes]
) -> dict[str, Any]:
    """Index every shared bar by all its panel IDs, keeping image axes separate."""
    if any(ax.get_axes_locator() is not None for ax in dedicated.values()):
        # A divider or inset starts with a placeholder box. Resolve all such
        # slots once on the root canvas, including those in a SubFigure.
        figure.canvas.figure.draw_without_rendering()
    bars = {}
    for scale in scales:
        first = next(iter(scale.images))
        artist = panels[first].artist
        unit = scale.images[first].units
        label = "" if unit is None else str(unit)
        if first in dedicated:
            cax = dedicated[first]
            box = cax.get_window_extent()
            orientation = "horizontal" if box.width > box.height else "vertical"
            bar = figure.colorbar(artist, cax=cax, orientation=orientation, label=label)
        else:
            bar = figure.colorbar(artist, ax=[panels[k].ax for k in scale.images], label=label, shrink=0.85)
        bars.update(dict.fromkeys(scale.images, bar))
    return bars
