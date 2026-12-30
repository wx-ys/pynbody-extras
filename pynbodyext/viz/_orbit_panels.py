"""Display measured orbit mixtures and comparisons without evaluating the potential."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np

from pynbodyext.imaging.image import ImageData
from pynbodyext.util.camera import Camera

from ._measured import _empty, _marginals, _quantity, _style
from ._panels import panels

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from matplotlib.figure import Figure

    from pynbodyext.analysis.schwarzschild import OrbitComparison, OrbitContributions, OrbitMaps, WeightFit

    from ._panels import PanelGrid

_LABELS = {
    "velocity": r"$V_{\rm los}$",
    "dispersion": r"$\sigma_{\rm los}$",
    "v_over_sigma": r"$V/\sigma$",
    "v_rms": r"$V_{\rm rms}$",
}


def _scale(key: str, images: list[Any]) -> dict[str, Any]:
    if key in ("brightness", "F"):
        return _style("surface_density", images)
    if key in ("velocity", "v_over_sigma", "Fv", "residual"):
        return _style("velocity", images)
    return _style(key, images)


def _layout(options: dict[str, Any], columns: int) -> None:
    if "camera" in options or "fields" in options:
        raise ValueError("Choose measured quantities and use the recorded geometry.")
    if options.get("axes") is None and options.get("mosaic") is None:
        options.setdefault("ncols", columns)


def _draw(
    images: dict[str, ImageData],
    camera: Camera,
    groups: list[list[str]],
    columns: int,
    options: dict[str, Any],
    weighting: str,
) -> PanelGrid:
    _layout(options, columns)
    if "scale_groups" not in options and not options.get("shared"):
        options["scale_groups"] = groups
        if not {"style", "unit", "units"}.intersection(options):
            styles = dict(options.get("styles") or {})
            for group in groups:
                if not set(styles).intersection(group):
                    label, field = group[0].split(".")
                    styles[group[0]] = _scale("residual" if label == "residual" else field, [images[k] for k in group])
            options["styles"] = styles
    grid = panels(images, camera=camera, **options)
    for name in grid.axes:
        p = grid[name]
        label, field = name.split(".")
        quantity = _LABELS.get(field, field.replace("_", " ").capitalize())
        if field == "brightness":
            quantity = "Surface mass density" if weighting == "mass" else "Surface brightness"
        title = "Model − target" if label == "residual" else label.replace("_", " ").capitalize()
        if name in grid.colorbars:
            grid.colorbars[name].set_label(_quantity(quantity, getattr(p.image, "units", None)))
        else:
            title += " · " + quantity
        if p.ax.get_title() == name:
            p.ax.set_title(title)
        if not np.isfinite(p.image.data).any():
            _empty(p, "No resolved pixels")
        elif field in ("brightness", "F") and label != "residual" and not p.image.data.any():
            _empty(p, "No weight in view")
    return grid


def orbit_panels(
    target: OrbitMaps,
    model: OrbitMaps,
    *,
    quantities: Sequence[str] = ("brightness", "velocity", "dispersion"),
    kinematic_mask: Any = None,
    **options: Any,
) -> PanelGrid:
    """Compare measured target, prediction and signed residual on the same detector.

    Parameters
    ----------
    target, model : OrbitMaps
        Independent or synthetic target and prediction for a matching
        camera, response, frame and weighting.
    quantities : sequence of str, optional
        One row per projected scalar. For a single field use a tuple.
    kinematic_mask : boolean image, optional
        Display velocities, dispersions and their ratios only where True.
        This common mask leaves flux maps and fitted constraints unchanged.
    **options
        Layout and scale overrides for viz.panels.

    Returns
    -------
    PanelGrid
        Registered images keyed by target.field, model.field and residual.field.

    Notes
    -----
    Residuals are model minus target in physical units over the entire
    common detector. Dark cells remain undefined in intensive fields.
    Selected fit rows and covariance whitening are recorded separately
    in the WeightFit. The first two columns share limits by default.

    Examples
    --------
    >>> from pynbodyext import viz
    >>> grid = viz.orbit_panels(target, view.predict(fit))
    >>> delta = grid["residual.velocity"].image
    """
    if isinstance(quantities, str) or not quantities or len(set(quantities)) != len(quantities):
        raise ValueError("Supply a sequence of distinct image quantities.")
    difference = model.difference(target, *quantities)
    if kinematic_mask is not None:
        keep = np.asarray(kinematic_mask)
        if np.ma.is_masked(kinematic_mask) or keep.dtype.kind != "b" or keep.shape != model["F"].shape:
            raise ValueError("Provide one boolean per detector pixel.")
    observations = [m.observation(*quantities) for m in (target, model, difference)]
    images: dict[str, ImageData] = {}
    groups = []
    for field in quantities:
        names = [prefix + "." + field for prefix in ("target", "model", "residual")]
        for key, o in zip(names, observations, strict=True):
            image = o.image(field)
            if kinematic_mask is not None and field in _LABELS:
                image = replace(image, data=np.where(keep, image.data, np.nan))
            images[key] = image
        groups.extend([names[:2], names[2:]])
    return _draw(images, Camera.from_dict(model["geometry"]["camera"]), groups, 3, options, model["weighting"])


def orbit_family_panels(
    view: OrbitContributions,
    weights: WeightFit,
    *,
    quantity: str = "brightness",
    families: Sequence[str] | None = None,
    **options: Any,
) -> PanelGrid:
    """Show total and candidate-family maps using the original sparse columns.

    Parameters
    ----------
    view : OrbitContributions
        A measured projection with fixed orbit order.
    weights : WeightFit
        A solution on the same library.
    quantity : str, optional
        One projected scalar to display.
    families : sequence of str, optional
        Defaults to every eligible label, including unclassified if present.
    **options
        Display options for viz.panels.

    Returns
    -------
    PanelGrid
        One common scale by default, with the total in the first panel.

    Notes
    -----
    The sum over all candidate families recovers the extensive fields.
    Velocities, dispersions and other ratios must be recomputed within
    each mixture. Frequency evidence can change with the time baseline.

    Examples
    --------
    >>> from pynbodyext import viz
    >>> grid = viz.orbit_family_panels(view, fit)
    >>> assert "total.brightness" in grid.axes
    """
    if families is None:
        families = np.unique(view.family[view.valid]).tolist()
    if isinstance(families, str) or not families or len(set(families)) != len(families):
        raise ValueError("Supply a sequence of distinct family candidates.")
    images = {}
    for label in ("total", *families):
        model = view.predict(weights, family=None if label == "total" else label)
        images[label + "." + quantity] = model.observation(quantity).image(quantity)
    return _draw(
        images, Camera.from_dict(view.geometry["camera"]), [list(images)], min(len(images), 4), options, view.weighting
    )


def orbit_distribution(
    histograms: Mapping[str, OrbitComparison], *, marginals: bool = False, **options: Any
) -> PanelGrid:
    """Display named mass histograms on common radius and circularity edges.

    Parameters
    ----------
    histograms : mapping
        Named outputs of WeightFit.distribution, including their bin edges.
    marginals : bool, default False
        Show independently scaled sums of visible bins.
    **options
        Display options for viz.panels.

    Returns
    -------
    PanelGrid
        Mass per bin with a common scale by default.

    Notes
    -----
    The circularity proxy and the stable circular-orbit reference epsilon
    have different definitions. Each panel indicates the fraction of the
    fitted mass represented by the selected bins.

    Examples
    --------
    >>> from pynbodyext import viz
    >>> hist = fit.distribution([0, 1, 2, 3], [-1, -0.5, 0, 0.5, 1])
    >>> grid = viz.orbit_distribution({"Fit": hist}, marginals=True)
    """
    if not histograms:
        raise ValueError("Supply at least one distribution.")
    first = next(iter(histograms.values()))
    coordinate = first["coordinate"]
    y_label = (
        r"$\epsilon = \langle L_z \rangle / J_c(E)$"
        if coordinate == "epsilon"
        else r"$\langle L_z\rangle/(r_{\rm rms} v_{\rm rms})$"
    )
    images = {}
    for key, h in histograms.items():
        if coordinate != h["coordinate"] or any(
            not np.array_equal(h[k], first[k]) for k in ("radius_edges", "circularity_edges")
        ):
            raise ValueError("Match radius edges, circularity edges and coordinate across panels.")
        images[key] = ImageData(
            np.asarray(h["mass"]).T,
            x_edges=h["radius_edges"],
            y_edges=h["circularity_edges"],
            units=h["mass"].units,
            x_label=r"$\langle r\rangle$",
            y_label=y_label,
        )
    _layout(options, min(len(images), 3))
    if "scale_groups" not in options:
        options.setdefault("shared", True)
    if not {"style", "styles", "unit", "units"}.intersection(options):
        options["style"] = _style("mass", list(images.values()))
    grid = panels(images, **options)
    for key, h in histograms.items():
        p = grid[key]
        p.ax.set_aspect("auto")
        if key in grid.colorbars:
            grid.colorbars[key].set_label(_quantity("Mass per bin", getattr(p.image, "units", None)))
        if p.ax.get_title() == key and float(h["total"]):
            p.ax.set_title(f"{key} · {float(h['mass'].sum()) / float(h['total']):.1%} in range")
        if not np.any(p.image.data):
            _empty(p, "No weight in range")
        if marginals:
            _marginals(p.ax, p.image)
    return grid


def orbit_sensitivity(
    comparison: OrbitComparison,
    *,
    labels: Sequence[str] | None = None,
    xlabel: str = "Fit",
    figsize: tuple[float, float] = (10, 5),
) -> Figure:
    """Compare data costs, concentration, mass shifts and candidate family fractions.

    Parameters
    ----------
    comparison : OrbitComparison
        Saved or live result of compare_fits.
    labels : sequence of str, optional
        One short experiment name per fit in reference order.
    xlabel : str, optional
        Name of the varied assumption.
    figsize : tuple, optional
        Figure size in inches.

    Returns
    -------
    matplotlib.figure.Figure
        Four panels in input order. Gaps indicate unavailable comparisons.

    Notes
    -----
    Only identical libraries admit an orbit-by-orbit mass distance.
    Interpret changes in chi square only with a fixed target, mask and
    error model. A larger effective count can result from duplicate starts.

    Examples
    --------
    >>> from pynbodyext import viz
    >>> fig = viz.orbit_sensitivity(comparison, labels=("Weak", "Strong"))
    """
    from matplotlib import pyplot as plt

    x = np.arange(len(comparison["chi2"]))
    if labels is None:
        labels = [str(i + 1) for i in x]
    if isinstance(labels, str) or len(labels) != len(x):
        raise ValueError("Use one label per fit.")
    fig, axes = plt.subplots(2, 2, figsize=figsize, layout="constrained", sharex=True)
    for ax, key, title, color in zip(
        axes.flat,
        ("chi2", "effective_orbits", "mass_l1"),
        (r"Data $\chi^2$", "Effective orbit count", r"$\sum_i |w_i - w_{i,1}|$ [$M_\odot$]"),
        ("#35677d", "#1b827a", "#a44c46"),
        strict=False,
    ):
        values = np.asarray(comparison[key])
        ax.set_ylabel(title)
        if np.isfinite(values).any():
            ax.plot(x, values, marker="o", color=color)
        else:
            ax.text(0.5, 0.5, "No matching columns", ha="center", va="center", transform=ax.transAxes)
    if "validation_chi2" in comparison:
        data = axes[0, 0]
        data.set_ylabel(r"$\chi^2$")
        data.lines[0].set_label("Fitted")
        data.plot(x, comparison["validation_chi2"], marker="s", color="#dd8231", label="Held out")
        data.legend(frameon=False)
    for ax in axes[1]:
        ax.set_xlabel(xlabel)
    last = axes[1, 1]
    for family, fraction in zip(comparison["families"], comparison["fractions"].T, strict=True):
        last.plot(x, fraction, marker="o", label=family)
    if comparison["families"]:
        last.legend(loc="center left", bbox_to_anchor=(1, 0.5), frameon=False)
    else:
        last.text(0.5, 0.5, "No family evidence", ha="center", va="center", transform=last.transAxes)
    last.set_ylabel("Mass fraction")
    last.set_ylim(-0.04, 1.04)
    for ax in axes.flat:
        ax.set_xticks(x, labels)
        ax.grid(axis="y", color="#c9d3d9", alpha=0.55)
        ax.spines[["top", "right"]].set_visible(False)
    return fig
