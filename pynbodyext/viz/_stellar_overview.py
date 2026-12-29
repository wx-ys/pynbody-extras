"""A registered comparison of the measured stellar populations and fitted coordinates."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from pynbodyext.analysis.stellar_maps import overview_data
from pynbodyext.util.arrays import scalar_in_units

from ._measured import _quantity, _style
from ._stellar_panels import _gaussians, _palette, _phase_details, _registered
from .images import _select

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from pynbodyext.analysis.stellar import StellarComponents

    from ._panels import PanelGrid


def _comparison(views: dict[str, Any], planes: dict[str, Any], figsize: tuple[float, float] | None) -> PanelGrid:
    """Use independent layouts for three orbital planes and a variable number of columns."""
    import matplotlib.pyplot as plt

    names = views["face"]["components"]
    n = len(names)
    top = list(planes)
    face = [f"face.{name}.surface_density" for name in names]
    side = [f"edge.{name}.surface_density" for name in names]
    velocity = [f"edge.{name}.velocity" for name in names]
    mass = [obs.image(f"{name}.surface_density") for obs in views.values() for name in names]
    vlos = [views["edge"].image(f"{name}.velocity") for name in names]
    compact = n == 1
    width = max(10.6, 2.6 * n + 1.6)
    height = 8.6 if compact else 4.7 + 2 * (width - 1.6) / n
    fig = plt.figure(figsize=figsize or (width, height), layout="constrained")
    try:
        slots = fig.add_gridspec(2, 1, height_ratios=[3.3, height - 3.3])
        chart = slots[0].subgridspec(1, 4, width_ratios=[1, 1, 1, 0.045])
        axes = {key: fig.add_subplot(chart[0, i]) for i, key in enumerate(top)}
        bars = {top[0]: fig.add_subplot(chart[0, -1])}
        if compact:
            body = slots[1].subgridspec(2, 3, width_ratios=(1, 1, 0.04))
            axes[face[0]] = fig.add_subplot(body[:, 0])
            axes[side[0]] = fig.add_subplot(body[0, 1])
            axes[velocity[0]] = fig.add_subplot(body[1, 1])
        else:
            body = slots[1].subgridspec(3, n + 1, width_ratios=[1] * n + [0.07], height_ratios=(2, 1, 1))
            for row, keys in enumerate((face, side, velocity)):
                axes.update({key: fig.add_subplot(body[row, col]) for col, key in enumerate(keys)})
        bars[face[0]] = fig.add_subplot(body[:-1, -1])
        bars[velocity[0]] = fig.add_subplot(body[-1, -1])
        return _registered(
            views,
            {
                "axes": axes,
                "scale_groups": [top, face + side, velocity],
                "cbar_axes": bars,
                "styles": {
                    top[0]: _style("mass", list(planes.values())),
                    face[0]: _style("surface_density", mass),
                    velocity[0]: _style("velocity", vlos),
                },
            },
            planes,
        )
    except Exception:
        plt.close(fig)
        raise


def _apertures(panel: Any, radii: tuple[float, float]) -> None:
    """Draw projected radii of the whole measured sample in the face-on chart."""
    for row, (q, r, style) in enumerate(zip((50, 90), radii, ("-", "--"), strict=True)):
        if not np.isfinite(r):
            continue
        color = ("white", "#98e8ec")[row]
        if r > 0:
            panel.aperture(r, linewidth=0.9, linestyle=style, edgecolor=color, alpha=0.85)
        panel.ax.text(
            0.045,
            0.15 - row * 0.095,
            rf"$R_{{{q}}}$  {r:.3g} kpc",
            color=color,
            transform=panel.ax.transAxes,
            fontsize=8,
            va="center",
            bbox={"facecolor": "#090c1b", "alpha": 0.7, "edgecolor": "none", "pad": 1},
        )


def _headers(grid: PanelGrid, face: Any, palette: dict[str, Any]) -> None:
    """Use source masses before either detector cut, even for a subset of columns."""
    full = float(face["mass_budget"]["total"][0])
    for i, name in enumerate(face["components"]):
        title = name.replace("_", " ").capitalize()
        if name != "total" and full > 0:
            fraction = float(face["mass_budget"][name][0]) / full
            text = "<0.1%" if 0 < fraction < 0.001 else f"{fraction:.1%}"
            title += "  ·  " + text
        if name == "total":
            title = "All stars"
        for j, (view, field) in enumerate(
            (("face", "surface_density"), ("edge", "surface_density"), ("edge", "velocity"))
        ):
            ax = grid[f"{view}.{name}.{field}"].ax
            ax.set_title(title if not j else "", fontsize=10.5, color="#182335", weight="medium", pad=8)
            if not j:
                ax.plot(
                    [0, 1],
                    [1.015, 1.015],
                    transform=ax.transAxes,
                    color=palette[name],
                    linewidth=2.5,
                    clip_on=False,
                    solid_capstyle="butt",
                )
            show_x = j == 2 or (j == 0 and len(face["components"]) == 1)
            ax.set_xlabel("x [kpc]" if show_x else "")
            ax.set_ylabel("" if i else ("y [kpc]" if j == 0 else "z [kpc]"))
            ax.tick_params(labelbottom=show_x, labelleft=i == 0, labelsize=8.5, length=3)


def _model(source: StellarComponents, planes: dict[str, Any], ellipses: Any, cuts: bool) -> tuple[dict, dict]:
    """Only marginalize covariances on axes present in the original fit."""
    fitted = source.method == "gmm" and bool(source.model)
    if cuts and not fitted:
        raise ValueError("Centre cuts require a fitted mixture.")
    curves: dict[str, Any] = {}
    thresholds: dict[str, Any] = {}
    if ellipses is not None and scalar_in_units(ellipses, None, "ellipses") <= 0:
        raise ValueError("Use a positive ellipse radius or None.")
    if fitted:
        config = source.settings
        for name in planes:
            _, x, y = name.split(".")
            if x in config["columns"] and y in config["columns"]:
                curves[name] = _gaussians(source, x, y, ellipses)
        if cuts:
            thresholds["epsilon"] = [
                config[k] for k in ("counter_cut", "warm_cut", "cold_cut") if config[k] is not None
            ]
            thresholds["energy_fraction"] = [config["energy_cut"]]
    return curves, thresholds


def stellar_overview(
    source: StellarComponents,
    *,
    components: str | Sequence[str] | None = None,
    soft: bool = False,
    width: Any = None,
    resolution: int = 192,
    sigma: float = 1.0,
    min_effective: float = 5,
    bins: int = 96,
    ellipses: float | None = 1.5,
    cuts: bool = False,
    radii: bool = True,
    colors: Mapping[str, Any] | None = None,
    figsize: tuple[float, float] | None = None,
) -> PanelGrid:
    """Compare the fitted stellar coordinates with two views of each population.

    Parameters
    ----------
    source : StellarComponents
        Existing decomposition in a resolved stellar frame.
    components : str or sequence, optional
        Include the total and these columns. By default include every positive
        mass population, including any unclassified remainder.
    soft : bool, default False
        Use expected instead of hard membership masses.
    width : length, optional
        Common horizontal extent in kpc. Defaults to 2.4 times the projected
        90 percent mass radius, or 30 kpc if that radius is zero or unavailable.
    resolution : int, default 192
        Horizontal pixel count. The side view has half as many rows, rounded up.
    sigma : float, default 1
        Gaussian smoothing width in pixels.
    min_effective : float, default 5
        Minimum effective star count for a velocity pixel.
    bins : int, default 96
        Bins per axis in the three phase planes.
    ellipses : float or None, default 1.5
        Mahalanobis radius on each fitted pair. Use None to hide the ellipses.
    cuts : bool, default False
        Draw the saved mixture centre thresholds on the first plane.
    radii : bool, default True
        Mark the face-on projected radii enclosing 50 and 90 percent of the
        total measured stellar mass before cropping and smoothing.
    colors : mapping, optional
        Component display colours for the headers and fitted ellipses.
    figsize : pair, optional
        Figure size in inches.

    Returns
    -------
    PanelGrid
        Three orbital planes and registered face-on density, edge-on density
        and line-of-sight mean velocity panels per column.

    See Also
    --------
    stellar_maps : Measure arbitrary fields and viewpoints.
    stellar_joint : Select axes, margins and per-population orbital panels.
    stellar_panels : Arrange measured observations on custom axes.

    Notes
    -----
    The phase planes count mass on rows finite in all three coordinates.
    Fractions use the full measured mass, even for a subset of components.
    The ellipses show marginal Gaussian covariances. The centre guides describe
    group names and have no per-particle membership interpretation.
    No stellar estimator or orbit calculation runs here.

    Examples
    --------
    >>> from pynbodyext import viz
    >>> grid = viz.stellar_overview(result, soft=True, width="30 kpc")
    >>> assert "face.total.surface_density" in grid.axes
    """
    if not isinstance(cuts, bool) or not isinstance(radii, bool):
        raise ValueError("cuts and radii must be Boolean.")
    result = _select(source, None)
    views, planes, radii_kpc = overview_data(
        result,
        components=components,
        soft=soft,
        width=width,
        resolution=resolution,
        sigma=sigma,
        min_effective=min_effective,
        bins=bins,
    )
    palette = _palette(result, colors)
    curves, thresholds = _model(result, planes, ellipses, cuts)
    grid = _comparison(views, planes, figsize)
    _headers(grid, views["face"], palette)
    if radii:
        _apertures(grid["face.total.surface_density"], radii_kpc)
    for i, key in enumerate(planes):
        panel = grid[key]
        _, x, y = key.split(".")
        panel.ax.set_title("")
        panel.ax.tick_params(labelsize=9)
        _phase_details(panel, x, y, curves.get(key, []), palette, cuts=thresholds if i == 0 else None)
    for key, label in (
        (next(iter(planes)), "Mass per bin"),
        ("face.total.surface_density", "Surface density"),
        ("edge.total.velocity", r"$V_{\rm los}$"),
    ):
        bar = grid.colorbars[key]
        bar.set_label(_quantity(label, getattr(grid[key].image, "units", None)))
        bar.ax.tick_params(labelsize=8.5)
    return grid
