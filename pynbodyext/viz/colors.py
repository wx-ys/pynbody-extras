"""Fit common display limits and map two registered measurements into one colour plane."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from matplotlib.colors import LogNorm, Normalize

from pynbodyext.imaging.image import ImageData
from pynbodyext.imaging.registration import check_edges, factor
from pynbodyext.plot.image import get_cmap


def _bounds(values: np.ndarray, scale: str, percentiles: tuple[float, float]) -> tuple[float, float]:
    if scale not in ("linear", "symmetric", "log"):
        raise ValueError("Choose a linear, symmetric or log scale.")
    q = np.asarray(percentiles)
    if q.shape != (2,) or q.dtype.kind not in "iuf" or not 0 <= q[0] < q[1] <= 100:
        raise ValueError("Choose two increasing percentiles between 0 and 100.")
    valid = np.isfinite(values)
    if scale == "log":
        valid &= values > 0
    if not valid.any():
        raise ValueError("No valid samples for this colour scale.")
    a, b = map(float, np.percentile(values[valid], q))
    if scale == "symmetric":
        radius = max(abs(a), abs(b)) or 1.0
        return -radius, radius
    if a == b:
        if scale == "log":
            return a / 1.1, b * 1.1
        pad = abs(a) * 0.05 or 0.5
        return a - pad, b + pad
    return a, b


def color_limits(
    first: ImageData, *others: ImageData, scale: str = "linear", percentiles: tuple[float, float] = (1, 99)
) -> tuple[float, float]:
    """Fit finite pixel percentiles over any number of maps, in the first map's units.

    Parameters
    ----------
    first : ImageData
        Reference map whose units define the output scale.
    *others : ImageData
        Further maps convertible to the first map's units.
    scale : {"linear", "symmetric", "log"}
        Rule for sample inclusion and symmetry.
    percentiles : pair of float
        Increasing lower and upper percentiles between 0 and 100.

    Returns
    -------
    tuple of float
        Increasing lower and upper bounds in reference units.

    See Also
    --------
    pynbodyext.viz.panels : Display maps with a common scale.

    Notes
    -----
    Pool finite pixels, giving each pixel equal weight. A log scale excludes
    nonpositive pixels. For a symmetric scale use ±max(|low|, |high|),
    with unit radius at zero. Constant ranges receive padding.
    An empty valid sample raises ValueError.

    Examples
    --------
    >>> from pynbodyext.imaging.image import as_image
    >>> from pynbodyext.viz import color_limits
    >>> color_limits(as_image([[-4.0, 2.0], [1.0, 0.0]]), scale="symmetric", percentiles=(0, 100))
    (-4.0, 4.0)
    """
    if not all(isinstance(m, ImageData) for m in (first, *others)):
        raise TypeError("Supply measured ImageData maps.")
    values = first.data.ravel()
    if others:
        values = np.concatenate(
            [
                values,
                *(
                    m.data.ravel() * factor(m.units, first.units, m.conversion_context, first.conversion_context)
                    for m in others
                ),
            ]
        )
    return _bounds(values, scale, percentiles)


def _norm(scale: str, limits: tuple[float, float]) -> Normalize:
    lo, hi = limits
    if scale not in ("linear", "symmetric", "log") or not np.isfinite([lo, hi]).all() or not lo < hi:
        raise ValueError("Supply increasing finite limits and a linear, symmetric or log scale.")
    if scale == "symmetric" and lo != -hi:
        raise ValueError("Symmetric limits must be centred on zero.")
    if scale == "log" and lo <= 0:
        raise ValueError("Log limits must be positive.")
    return (LogNorm if scale == "log" else Normalize)(lo, hi, clip=True)


def _label(image: ImageData, axis: str) -> str:
    label = image.label or axis
    return label if image.units is None else f"{label} [{image.units}]"


@dataclass(frozen=True, eq=False)
class Bivariate:
    """Display-only RGBA pixels and their two physical coordinate scales.

    Attributes
    ----------
    x : ImageData
        Intensity input in [y, x] image order, retaining physical units.
    y : ImageData
        Registered hue input, sharing x's detector shape and physical edges.
    xnorm : Normalize
        Mapping from physical coordinates to clipped palette coordinates.
    ynorm : Normalize
        Mapping from physical coordinates to clipped palette coordinates.
    palette : ndarray
        Colour table ordered by normalized y then x with four channels.
    rgba : ndarray
        Display intensities and alpha in (ny, nx, 4) order.

    See Also
    --------
    bivariate : Build this display from two registered measurements.

    Notes
    -----
    Use the original maps for physical measurements. Lookup and clipping can assign
    many distinct pairs the same colour. Jointly invalid pixels are transparent.

    Examples
    --------
    Map two pixels with one missing intensity.

    >>> from pynbodyext import viz
    >>> import numpy as np
    >>> x = viz.image([[1.0, np.nan]])
    >>> y = viz.image([[1.0, 3.0]])
    >>> pair = viz.bivariate(x, y, xlim=(0, 2), ylim=(0, 4))
    >>> assert pair.rgba[0, 1, 3] == 0 and y.data[0, 1] == 3
    """

    x: ImageData
    y: ImageData
    xnorm: Normalize
    ynorm: Normalize
    palette: np.ndarray
    rgba: np.ndarray

    def display(self, ax: Any = None, *, legend_ax: Any = None) -> Any:
        """Draw the registered pixels and a two-dimensional key, returning the image artist."""
        if ax is None:
            import matplotlib.pyplot as plt

            if legend_ax is not None:
                raise ValueError("Supply the map axes alongside the legend axes.")
            _, (ax, legend_ax) = plt.subplots(1, 2, figsize=(8, 4), width_ratios=(2, 1), layout="constrained")
        if legend_ax is None:
            legend_ax = ax.inset_axes([1.06, 0.22, 0.5, 0.56])
        if self.x.uniform:
            extent = self.x.extent or (0, self.x.shape[1], 0, self.x.shape[0])
            artist = ax.imshow(self.rgba, origin="lower", extent=extent, interpolation="nearest")
        else:
            artist = ax.pcolormesh(self.x.x_edges, self.x.y_edges, self.rgba, shading="flat")
            ax.set_aspect("equal")
        edges = []
        for norm, n, axis in ((self.xnorm, self.palette.shape[1], "x"), (self.ynorm, self.palette.shape[0], "y")):
            edges.append(norm.inverse(np.linspace(0.0, 1.0, n + 1)))
            if isinstance(norm, LogNorm):
                getattr(legend_ax, f"set_{axis}scale")("log")
        legend_ax.pcolormesh(*edges, self.palette, shading="flat")
        legend_ax.set(xlabel=_label(self.x, "x"), ylabel=_label(self.y, "y"))
        return artist


def bivariate(
    x: ImageData,
    y: ImageData,
    *,
    cmap: Any = "coolwarm",
    xscale: str = "linear",
    yscale: str = "linear",
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] | None = None,
    percentiles: tuple[float, float] = (1, 99),
) -> Bivariate:
    """Map x to intensity and y to hue or supply a [y, x, RGB(A)] colour table.

    Parameters
    ----------
    x : ImageData
        Intensity input in [y, x] image order, retaining physical units.
    y : ImageData
        Registered hue input, sharing x's detector shape and physical edges.
    cmap : str or array_like, default 'coolwarm'
        Matplotlib map or [y, x, 3 or 4] lookup table in [0, 1].
    xscale : str, default 'linear'
        Choose linear, symmetric about zero or positive-only log scaling.
    yscale : str, default 'linear'
        Choose linear, symmetric about zero or positive-only log scaling.
    xlim : tuple[float, float] | None, optional
        Fixed increasing limits in the corresponding field units.
    ylim : tuple[float, float] | None, optional
        Fixed increasing limits in the corresponding field units.
    percentiles : tuple[float, float], default (1, 99)
        Lower and upper percentages for automatic bounds.

    Returns
    -------
    Bivariate
        Source maps, Matplotlib normalizations, palette and display RGBA array.

    See Also
    --------
    color_limits : Choose consistent display bounds across images.

    Notes
    -----
    Use finite pixel pairs for both scales. Log axes additionally exclude
    nonpositive values. Invalid pairs stay transparent. With a named palette y
    selects hue and x scales RGB intensity from 0.08 to 1.

    Examples
    --------
    Use equal hue at two opposite ends of the intensity scale.

    >>> from pynbodyext import viz
    >>> import numpy as np
    >>> x = viz.image([[0.0, 1.0]])
    >>> y = viz.image([[1.0, 1.0]])
    >>> p = viz.bivariate(x, y, xlim=(0, 1), ylim=(0, 2))
    >>> assert np.allclose(p.rgba[0, 0, :3], 0.08 * p.rgba[0, 1, :3])
    """
    if not isinstance(x, ImageData) or not isinstance(y, ImageData) or x.shape != y.shape:
        raise ValueError("Choose two ImageData maps of equal shape.")
    check_edges(y, (x.x_edges, x.y_edges), (x.x_units, x.y_units), x.conversion_context)
    valid = np.isfinite(x.data) & np.isfinite(y.data)
    if xscale == "log":
        valid &= x.data > 0
    if yscale == "log":
        valid &= y.data > 0
    xn = _norm(xscale, _bounds(x.data[valid], xscale, percentiles) if xlim is None else xlim)
    yn = _norm(yscale, _bounds(y.data[valid], yscale, percentiles) if ylim is None else ylim)
    if isinstance(cmap, str):
        hue = get_cmap(cmap)(np.linspace(0, 1, 256))
        palette = np.broadcast_to(hue[:, None, :], (256, 256, 4)).copy()
        palette[:, :, :3] *= np.linspace(0.08, 1, 256)[None, :, None]
    else:
        palette = np.asarray(cmap, dtype=float)
        if (
            palette.ndim != 3
            or min(palette.shape[:2]) < 2
            or palette.shape[2] not in (3, 4)
            or not np.all((palette >= 0) & (palette <= 1))
        ):
            raise ValueError("Supply a finite [ny, nx, 3 or 4] table in [0,1] with both dimensions >= 2.")
        if palette.shape[2] == 3:
            palette = np.pad(palette, ((0, 0), (0, 0), (0, 1)), constant_values=1)
        else:
            palette = palette.copy()
    rgba = np.zeros((*x.shape, 4), dtype=float)
    ny, nx = palette.shape[:2]
    ix = np.minimum((np.asarray(xn(x.data[valid])) * nx).astype(np.intp), nx - 1)
    iy = np.minimum((np.asarray(yn(y.data[valid])) * ny).astype(np.intp), ny - 1)
    rgba[valid] = palette[iy, ix]
    return Bivariate(x, y, xn, yn, palette, rgba)
