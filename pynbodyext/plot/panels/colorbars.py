"""Bind one Matplotlib colour bar to each fitted scale, independently of panel layout."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Sequence

    from matplotlib.axes import Axes

    from .layers import Panel
    from .scales import Scale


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
