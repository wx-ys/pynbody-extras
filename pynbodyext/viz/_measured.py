"""Shared display scales, labels and marginals for measured stellar and orbit maps."""

from __future__ import annotations

from typing import Any

import numpy as np


def _style(field: str, images: list[Any]) -> dict[str, Any]:
    if field == "velocity":
        limit = max(float(np.fmax.reduce(np.abs(image.data).ravel(), initial=0)) for image in images) or 1.0
        return {"cmap": "RdBu_r", "vmin": -limit, "vmax": limit, "bad": "#eef0f4"}
    if field in {"mass", "luminosity", "surface_density"}:
        peak = max(float(np.fmax.reduce(image.data.ravel(), initial=0)) for image in images)
        if peak * 1e-4 > 0 and all(im.units == images[0].units for im in images):
            return {"cmap": "magma", "norm": "log", "vmin": peak * 1e-4, "vmax": peak, "bad": "#000004"}
        return {"cmap": "magma", "vmin": 0, "stretch": "sqrt"}
    palette = {"dispersion": "cividis", "age": "viridis", "metallicity": "plasma"}
    return {"cmap": palette.get(field, "viridis"), "bad": "#eef0f4"}


def _quantity(name: str, unit: Any) -> str:
    symbol = unit.latex() if hasattr(unit, "latex") else str(unit or "")
    return name + (f" [${symbol}$]" if symbol else "")


def _empty(panel: Any, message: str) -> None:
    """Label missing data explicitly, with contrast independent of the colour map."""
    panel.ax.text(
        0.5,
        0.5,
        message,
        ha="center",
        va="center",
        transform=panel.ax.transAxes,
        color="#f7f9fc",
        fontsize=9,
        bbox={"facecolor": "#263246", "edgecolor": "none", "pad": 4, "alpha": 0.88},
    )


def _marginals(ax: Any, image: Any) -> None:
    from mpl_toolkits.axes_grid1 import make_axes_locatable

    divider = make_axes_locatable(ax)
    top = divider.append_axes("top", size="19%", pad=0.06, sharex=ax)
    right = divider.append_axes("right", size="19%", pad=0.06, sharey=ax)
    top.set_title(ax.get_title())
    ax.set_title("")
    for side, edges, axis, orientation in (
        (top, image.x_edges, 0, "vertical"),
        (right, image.y_edges, 1, "horizontal"),
    ):
        side.stairs(image.data.sum(axis=axis), edges, orientation=orientation, fill=True, color="#35677d")
        side.set_axis_off()
