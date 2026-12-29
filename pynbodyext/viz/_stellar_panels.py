"""Shared scales and camera registration for measured stellar comparisons."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import numpy as np
from pynbody import units

from pynbodyext.analysis.stellar import StellarComponents
from pynbodyext.analysis.stellar_maps import stellar_phase
from pynbodyext.calculate.bins.observations import Observation
from pynbodyext.plot.panels.layout import select_fields
from pynbodyext.util.arrays import scalar_in_units

from ._panels import PanelGrid, _maps, panels
from .images import _select

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pynbodyext.imaging.image import ImageData, RGBImage


def _same_totals(first: Observation, view: Observation) -> bool:
    """Check source budgets before selecting either detector slab."""
    for name in ("mass_budget", "luminosity_budget"):
        a, b = first[name], view[name]
        if a.keys() != b.keys():
            return False
        for key in a:
            try:
                total = b[key].in_units(a[key].units)
            except units.UnitsException:
                return False
            if not np.isclose(float(total[0]), float(a[key][0]), rtol=1e-10, atol=0):
                return False
    return True


def _observations(source: Any) -> dict[str, Observation]:
    if isinstance(source, Observation):
        views = {"": source}
    elif (
        isinstance(source, Mapping)
        and source
        and all(isinstance(k, str) and k.strip() and "." not in k for k in source)
    ):
        views = dict(source)
    else:
        raise TypeError("Supply stellar observations with nonempty view names without dots.")
    first = next(iter(views.values()))
    for view in views.values():
        if not isinstance(view, Observation) or view.geometry != "stellar":
            raise TypeError("Measure stellar maps before drawing panels.")
        if view is first:
            continue
        if (
            any(
                view[key] != first[key]
                for key in ("components", "fields", "soft", "sigma", "weight", "min_effective", "time", "membership")
            )
            or view["frame"]["box_size"] != first["frame"]["box_size"]
            or not _same_totals(first, view)
            or any(view.camera[key] != first.camera[key] for key in ("center", "width", "resolution", "depth"))
            or any(
                not np.array_equal(first["frame"][k], view["frame"][k], equal_nan=True)
                for k in ("center", "bulk_velocity", "axis")
            )
        ):
            raise ValueError(
                "Match the frame, epoch, grid, fields, budgets, components, weighting and smoothing across views."
            )
    return views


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


def _grouped(images: dict[str, ImageData | RGBImage], options: dict[str, Any], columns: int) -> PanelGrid:
    selection = select_fields(images, options.pop("fields", None))
    if options.get("axes") is None and options.get("mosaic") is None:
        options.setdefault("ncols", min(columns, len(selection)))
    if not options.get("shared") and "scale_groups" not in options:
        groups: dict[str, list[str]] = {}
        for name, key in selection.items():
            groups.setdefault(key.rsplit(".", 1)[-1], []).append(name)
        options["scale_groups"] = list(groups.values())
        if not any(key in options for key in ("style", "unit", "units")):
            styles = dict(options.get("styles") or {})
            for field, group in groups.items():
                if not styles.keys() & set(group):
                    styles[group[0]] = _style(field, [images[selection[key]] for key in group])
            options["styles"] = styles
    return panels(images, fields=selection, **options)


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


def _labels(grid: PanelGrid) -> None:
    """Separate column identity from the physical quantity shared by a row."""
    bars = grid.colorbars
    for key in grid.axes:
        p = grid[key]
        prefix, field = p.field.rsplit(".", 1)
        title = prefix.replace("_", " ").replace(".", " · ")
        quantity = {"velocity": r"$V_{\rm los}$", "dispersion": r"$\sigma_{\rm los}$"}.get(
            field, field.replace("_", " ").capitalize()
        )
        if key in bars and not any(bars[k] is bars[key] and grid[k].field.rsplit(".", 1)[1] != field for k in bars):
            bars[key].set_label(_quantity(quantity, getattr(p.image, "units", None)))
        else:
            title += " · " + quantity
        if p.ax.get_title() == key and key == p.field:
            p.ax.set_title(title)


def stellar_panels(observation: Observation | Mapping[str, Observation], **options: Any) -> PanelGrid:
    """Draw measured stellar maps with common scales across groups and views.

    Parameters
    ----------
    observation : Observation or mapping
        One stellar observation or named projections of the same sample.
        View names prepend panel IDs, e.g. face.disk.mass.
    **options
        Override the layout or colour settings of viz.panels. Use fields
        to select panels and styles to override a quantity by one member ID.

    Returns
    -------
    PanelGrid
        Panels retaining each detector, source layers and shared colour bars.

    Notes
    -----
    Columns compare populations. Rows compare views within each physical field.
    Use symmetric limits for velocity. Show four decades below the peak of mass
    or light on a log scale, drawing empty bins dark. All-zero groups use a
    square-root scale. All limits use the selected grids. No calculator
    is evaluated. For independently scaled views use viz.panels.

    Examples
    --------
    >>> from pynbodyext import viz
    >>> face = viz.stellar_maps(result, components="total", fields="mass")
    >>> edge = viz.stellar_maps(result, components="total", fields="mass", view="edge-on")
    >>> grid = viz.stellar_panels({"face": face, "edge": edge})
    >>> assert grid.colorbars["face.total.mass"] is grid.colorbars["edge.total.mass"]
    """
    if "camera" in options:
        raise ValueError("Use the cameras recorded by stellar_maps.")
    views = _observations(observation)
    return _registered(views, options)


def _registered(
    views: dict[str, Observation], options: dict[str, Any], extra: Mapping[str, ImageData] | None = None
) -> PanelGrid:
    """Use one shared panel layout while retaining each field's original detector."""
    first = next(iter(views.values()))
    registered = {}
    images: dict[str, ImageData | RGBImage] = dict(extra or {})
    layers = {name: _maps(view, None, None) for name, view in views.items()}
    fields = dict.fromkeys(field for view in views.values() for field in view["fields"])
    for field in fields:
        for name, (maps, _, factory) in layers.items():
            if field not in views[name]["fields"]:
                continue
            for group in views[name]["components"]:
                key = f"{group}.{field}"
                label = f"{name}.{key}" if name else key
                images[label] = maps[key]
                registered[label] = (factory, key, maps)
    grid = _grouped(images, options, len(first["components"]))
    if not extra:
        _labels(grid)
    drawn = {}
    for panel_id in grid.axes:
        p = grid[panel_id]
        if p.field not in registered:
            drawn[panel_id] = p
            continue
        if not np.isfinite(p.image.data).any():
            _empty(p, "No resolved pixels")
        elif p.field.endswith((".mass", ".luminosity", ".surface_density")) and not p.image.data.any():
            _empty(p, "No light in view" if p.field.endswith(".luminosity") else "No mass in view")
        factory, key, maps = registered[p.field]
        drawn[panel_id] = factory(p.ax, p.artist, p.image, key, maps)
    return PanelGrid(grid.figure, drawn, grid.colorbars, None)


_COLORS = {
    "total": "#475569",
    "bulge": "#ff8c60",
    "halo": "#ffd35e",
    "warm_disk": "#55daae",
    "cold_disk": "#57bdf6",
    "counter_disk": "#e997ef",
    "disk": "#57bdf6",
    "thin_disk": "#57bdf6",
    "thick_disk": "#55daae",
    "unclassified": "#9ca8bd",
}
_FALLBACK = ("#5ccdea", "#f3ad66", "#b6a3fe", "#86db98", "#f891b1", "#f4da78")
_PHASE_LABELS = {
    "epsilon": r"$\epsilon = j_z / j_c(E)$",
    "energy_fraction": r"$E / E_{\mathrm{scale}}$",
    "jp_over_jc": r"$j_\perp / j_c(E)$",
}


def _palette(source: Any, colors: Mapping[str, Any] | None) -> dict[str, Any]:
    """Keep the same physical name in the same colour through a panel selection."""
    from matplotlib.colors import to_rgb

    names = ("total", *getattr(source, "names", ()), "unclassified")
    chosen = dict(colors or {})
    if unknown := set(chosen).difference(names):
        raise ValueError(f"Unknown component colours for {sorted(unknown)}.")
    return {
        key: to_rgb(chosen.get(key, _COLORS.get(key, _FALLBACK[i % len(_FALLBACK)]))) for i, key in enumerate(names)
    }


def _phase_details(
    panel: Any,
    x: str,
    y: str,
    curves: list[tuple[str, dict[str, Any]]],
    colors: Mapping[str, Any],
    component: str = "total",
    cuts: Mapping[str, Any] | None = None,
) -> None:
    """Decorate a measured plane while keeping the selected bin limits fixed."""
    from matplotlib import patheffects
    from matplotlib.patches import Ellipse

    ax = panel.ax
    if not panel.image.data.any():
        _empty(panel, "No weight in range")
    ax.set_aspect("auto")
    ax.set_autoscale_on(False)
    if x in _PHASE_LABELS:
        ax.set_xlabel(_PHASE_LABELS[x])
    if y in _PHASE_LABELS:
        ax.set_ylabel(_PHASE_LABELS[y])
    if cuts:
        for key, draw in ((x, ax.axvline), (y, ax.axhline)):
            for value in cuts.get(key, ()):
                draw(value, color="#e2e8f0", linewidth=0.85, linestyle=(0, (3, 3)), alpha=0.8)
    for group, params in curves:
        if component in ("total", group):
            color = colors[group]
            outline = [patheffects.withStroke(linewidth=2.6, foreground="#111729", alpha=0.72)]
            ax.add_patch(
                Ellipse(**params, facecolor="none", edgecolor=color, linewidth=1.35, label=group, path_effects=outline)
            )
            ax.plot(
                *params["xy"],
                marker="x",
                markersize=5,
                color=color,
                markeredgewidth=1.4,
                linestyle="none",
                path_effects=outline,
            )


def _gaussians(source: Any, x: str, y: str, radius: Any) -> list[tuple[str, dict[str, Any]]]:
    if radius is None:
        return []
    scale = scalar_in_units(radius, None, "ellipses")
    if scale <= 0 or not isinstance(source, StellarComponents) or source.method != "gmm" or not source.model:
        raise ValueError("Use a positive ellipse radius with a fitted mixture.")
    axes = source.settings["columns"]
    if x not in axes or y not in axes or x == y:
        raise ValueError("Both ellipse axes must be distinct fitted coordinates.")
    order = [axes.index(x), axes.index(y)]
    model = source.model
    curves = []
    for group, mu, cov in zip(model["groups"], model["means"], model["covariance"], strict=True):
        values, basis = np.linalg.eigh(cov[np.ix_(order, order)])
        width, height = 2 * scale * np.sqrt(values)
        angle = np.rad2deg(np.arctan2(basis[1, 0], basis[0, 0]))
        curves.append((source.names[group], {"xy": mu[order], "width": width, "height": height, "angle": angle}))
    return curves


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


def stellar_joint(
    source: Any,
    x: str = "epsilon",
    y: str = "energy_fraction",
    *,
    components: str | Sequence[str] | None = "total",
    soft: bool = False,
    bins: Any = 96,
    frequencies: Any = None,
    weight: str = "mass",
    ellipses: float | None = None,
    colors: Mapping[str, Any] | None = None,
    marginals: bool = False,
    **options: Any,
) -> PanelGrid:
    """Draw a joint stellar distribution with optional marginal sums and fitted contours.

    Parameters
    ----------
    source : StellarFeatures or StellarComponents
        Measured orbital features or component assignments.
    x, y : str, optional
        Pair of coordinates supported by stellar_phase.
    components : str or sequence, optional
        Panel IDs. Show the total by default or use None for every population.
    soft, bins, frequencies, weight : optional
        Selection, common edges, orbit measurements and
        mass or number weighting as in stellar_phase.
    ellipses : float, optional
        Positive Mahalanobis radius in a fitted pair of Gaussian coordinates.
    colors : mapping, optional
        Display colours for fitted clusters, keyed by physical component name.
    marginals : bool, default False
        Show independently scaled sums of the visible bins along the two axes.
    **options
        Colour scale and layout options of viz.panels.

    Returns
    -------
    PanelGrid
        Registered bin edges and per-bin weights in each displayed image.

    Notes
    -----
    The total panel shows every fitted ellipse. A physical component shows
    only its associated clusters. These contours describe marginal covariance
    and cannot establish membership, physical boundaries or coverage levels.
    Marginal profiles are per bin even for unequal bins. No fitting takes place.

    Examples
    --------
    >>> from pynbodyext import viz
    >>> grid = viz.stellar_joint(result, "jz", "energy", marginals=True)
    >>> assert "total" in grid.axes
    """
    source = _select(source, None)
    curves = _gaussians(source, x, y, ellipses)
    palette = _palette(source, colors)
    images = stellar_phase(
        source, x, y, components=components, soft=soft, bins=bins, frequencies=frequencies, weight=weight
    )
    if "camera" in options:
        raise ValueError("Orbital coordinates have no detector camera.")
    if "scale_groups" not in options:
        options.setdefault("shared", True)
    if not any(key in options for key in ("style", "unit", "units")):
        options["style"] = _style("mass", list(images.values()))
    grid = panels(images, **options)
    for name in grid.axes:
        p = grid[name]
        p.ax.set_aspect("auto")
        if name in grid.colorbars:
            grid.colorbars[name].set_label(
                _quantity("Mass per bin" if weight == "mass" else "Count per bin", getattr(p.image, "units", None))
            )
        if p.ax.get_title() == name:
            p.ax.set_title(name.replace("_", " "))
        _phase_details(p, x, y, curves, palette, p.field)
        if marginals:
            _marginals(p.ax, p.image)
    return grid
