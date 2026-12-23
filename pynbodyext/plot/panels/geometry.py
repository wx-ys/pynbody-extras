"""Allocate image and colour-bar axes on regular grids, named mosaics or existing figures."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import numpy as np
from matplotlib.axes import Axes

if TYPE_CHECKING:
    from collections.abc import Sequence

    from matplotlib.typing import HashableList


def _grid_options(options: Mapping[str, Any] | None) -> dict[str, Any]:
    if options is None:
        return {}
    if not isinstance(options, Mapping):
        raise ValueError("Supply GridSpec options as a mapping.")
    kw = dict(options)
    for key in ("width_ratios", "height_ratios"):
        if key in kw and kw[key] is not None:
            ratios = np.asarray(kw[key])
            if (
                ratios.ndim != 1
                or ratios.dtype.kind not in "iuf"
                or not np.isfinite(ratios).all()
                or np.any(ratios <= 0)
            ):
                raise ValueError(f"Use finite positive {key}.")
    return kw


def _pattern(mosaic: str | Sequence[Sequence[str]]) -> str | list[HashableList[str]]:
    """Pass compact strings through and normalize a table of panel IDs."""
    if isinstance(mosaic, str):
        return mosaic
    rows: list[HashableList[str]] = []
    for row in mosaic:
        if not all(isinstance(label, str) and label for label in row):
            raise ValueError("Use nonempty strings for the panel and colour-bar IDs in a mosaic.")
        rows.append(list(row))
    return rows


def check_image_axes(ax: Axes) -> None:
    """Matplotlib stores the owning bar on its axes, even across separate plots."""
    if getattr(ax, "_colorbar", None) is not None:
        raise ValueError("A colour-bar axes cannot also display an image.")


def check_independent(ax: Axes) -> None:
    """Changing limits in a detail or bar must not resize another viewport."""
    if any(len(group.get_siblings(ax)) > 1 for group in (ax.get_shared_x_axes(), ax.get_shared_y_axes())):
        raise ValueError("Use independent axes that do not share x or y coordinates.")


def check_native(axes: Mapping[str, Axes], bars: Mapping[str, Axes]) -> Any:
    """Reject aliasing before a colour bar can change a caller's axis limits."""
    all_axes = [*axes.values(), *bars.values()]
    if not all(isinstance(ax, Axes) for ax in all_axes):
        raise ValueError("Supply Matplotlib axes for each panel and colour bar.")
    figure = all_axes[0].figure
    if figure is None or len(set(all_axes)) != len(all_axes) or any(ax.figure is not figure for ax in all_axes):
        raise ValueError("Use distinct axes in the same figure.")
    for ax in axes.values():
        check_image_axes(ax)
    for bar in bars.values():
        if bar.has_data():
            raise ValueError("Use an empty, dedicated axes for each colour bar.")
        check_independent(bar)
    return figure


def make_axes(
    names: list[str],
    *,
    axes: Mapping[str, Axes] | None,
    ncols: int | None,
    figsize: tuple[float, float] | None,
    mosaic: str | Sequence[Sequence[str]] | None,
    gridspec_kw: Mapping[str, Any] | None,
    targets: Mapping[str, str | Axes],
) -> tuple[Any, dict[str, Axes], dict[str, Axes]]:
    """Return the figure and separate mappings for panels and dedicated bars."""
    slots = {slot for slot in targets.values() if isinstance(slot, str)}
    if slots.intersection(names) or "." in slots or "" in slots:
        raise ValueError("Name colour-bar slots separately from panels and empty cells.")
    required = set(names) | slots
    if axes is not None:
        if any(value is not None for value in (ncols, figsize, mosaic, gridspec_kw)) or set(axes) != required:
            raise ValueError("Supply either matching named axes or automatic layout options.")
        images = {name: axes[name] for name in names}
        bars = {name: axes[slot] if isinstance(slot, str) else slot for name, slot in targets.items()}
        return check_native(images, bars), images, bars

    if any(not isinstance(slot, str) for slot in targets.values()):
        raise ValueError("Use native colour-bar axes together with native panel axes.")
    if mosaic is not None and ncols is not None:
        raise ValueError("Choose either mosaic or ncols.")
    if mosaic is None and slots:
        raise ValueError("Named colour-bar slots require a mosaic or named axes.")
    kw = _grid_options(gridspec_kw)
    # Constrained layout controls outer margins itself. Respect explicit
    # GridSpec margins when the caller has chosen a fixed page geometry.
    engine = "none" if kw.keys() & {"left", "right", "bottom", "top"} else "constrained"
    if mosaic is None:
        cols = min(3, len(names)) if ncols is None else ncols
        if isinstance(cols, bool) or not isinstance(cols, int) or not 1 <= cols <= len(names):
            raise ValueError("Choose a positive number of columns no greater than the number of panels.")
        rows = (len(names) + cols - 1) // cols
        if figsize is None:
            figsize = (4.5 * cols, 4 * rows)

    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=figsize, layout=engine)
    try:
        if mosaic is not None:
            cells = fig.subplot_mosaic(_pattern(mosaic), gridspec_kw=kw)
            if set(cells) != required:
                raise ValueError("Mosaic labels must match the selected panel IDs and named colour-bar slots.")
            images = {name: cells[name] for name in names}
            bars = {name: cells[slot] for name, slot in targets.items() if isinstance(slot, str)}
        else:
            axs = fig.subplots(rows, cols, squeeze=False, gridspec_kw=kw)
            for unused in axs.ravel()[len(names) :]:
                unused.remove()
            images = dict(zip(names, axs.ravel()[: len(names)], strict=True))
            bars = {}
        return fig, images, bars
    except Exception:
        # Matplotlib may have created part of a mosaic before rejecting a span.
        plt.close(fig)
        raise
