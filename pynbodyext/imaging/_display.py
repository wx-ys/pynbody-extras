"""Typed display operations for measured images, with one lazy plotting adapter.

Importing this module registers the view. Numerical normalization stays here
so it can run without importing Matplotlib or registering colour maps.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from .image.ops import ImageOps, register_ops
from .image.smooth import normalize

if TYPE_CHECKING:
    from collections.abc import Sequence
    from types import ModuleType

    from matplotlib.axes import Axes
    from matplotlib.collections import QuadMesh
    from matplotlib.colorbar import Colorbar
    from matplotlib.colors import Colormap, Normalize
    from matplotlib.contour import ContourSet
    from matplotlib.image import AxesImage
    from numpy.typing import ArrayLike

    from pynbodyext.plot.image._types import Artist
    from pynbodyext.plot.image.compose import ComposeOps

    from .image.adaptive import AdaptiveMap
    from .image.data import ImageData
    from .volume import RenderResult


def _plot() -> ModuleType:
    # ADR-056 permits this single call-time dependency on the presentation layer.
    from pynbodyext.plot import _adapters

    return _adapters


def _compose(image: ImageData) -> ComposeOps:
    return _plot().ComposeOps(image)


def named_color(name: str) -> tuple[float, float, float]:
    """Resolve an explicit colour name when constructing a transfer function."""
    return _plot().named_color(name)


def draw_frame(
    frame: RenderResult, ax: Axes | None, *, white: float, softening: float | None, **kwargs: Any
) -> AxesImage:
    """Display a rendered frame on the caller's axes or the current axes."""
    return _plot().draw_frame(frame, ax, white=white, softening=softening, **kwargs)


@dataclass(frozen=True)
class DisplayOps(ImageOps):
    """Display an image, draw contours or map values to colours using its detector coordinates.

    Attributes
    ----------
    image : ImageData
        Measured scalar image in [y, x] order with its existing units and
        geometry.

    See Also
    --------
    ImageData : Access the underlying measurement.

    Notes
    -----
    Everything that turns values into a figure lives here — the stretch
    (:meth:`normalize`), the colours (:meth:`to_rgba`), the artists
    (:meth:`imshow`, :meth:`pcolormesh`, :meth:`draw`, :meth:`contour`) and
    :meth:`add_colorbar` — so "what does this image look like" is one namespace,
    next to the families that change the values.

    Normalization is numerical. Requesting an artist or a named colour map loads
    Matplotlib. Uniform maps use imshow and uneven maps use pcolormesh.

    Display maps numerical pixels to RGBA in (row y, column x, channel) order. Colour limits and
    stretches affect appearance only. Use the original pixels for measurements.

    Examples
    --------
    Use a measured image spanning 1 to 12 K.

    >>> import numpy as np
    >>> from pynbodyext.imaging.image.data import ImageData
    >>> image = ImageData(np.arange(1.0, 13.0).reshape(3, 4), units="K")
    >>> from pynbodyext.plot.image.display import DisplayOps
    >>> v = DisplayOps(image)
    >>> scaled = v.normalize()
    >>> assert scaled.data.min() == 0 and scaled.data.max() == 1 and image.data.max() == 12

    >>> import numpy as np
    >>> from pynbodyext.imaging.image.data import ImageData
    >>> image = ImageData(np.array([[1.0, 2.0], [3.0, 4.0]]))
    >>> rgba = image.display.to_rgba(cmap="viridis")
    >>> assert rgba.shape == (2, 2, 4)
    """

    def normalize(
        self,
        *,
        vmin: float | None = None,
        vmax: float | None = None,
        stretch: str = "linear",
        percentiles: tuple[float, float] | None = None,
        asinh_a: float = 10.0,
    ) -> ImageData:
        """Map this image's values to ``[0, 1]``, keeping its geometry.

        The usual way to lift faint structure before drawing, or to prepare values
        for compositing.

        Parameters
        ----------
        vmin, vmax : float, optional
            Limits of the mapping; default to the data range, or to *percentiles*.
        stretch : {"linear", "sqrt", "log", "asinh", "hist"}, default: "linear"
            Display stretch.  ``"log"`` lifts faint structure, ``"asinh"`` is the
            astronomical alternative, ``"hist"`` equalises over the whole image.
        percentiles : (float, float), optional
            Percentiles used for whichever of *vmin*/*vmax* is not given, e.g.
            ``(1, 99)`` to keep a bright source from flattening the rest.
        asinh_a : float, default: 10.0
            Softening parameter of the ``"asinh"`` stretch.

        Returns
        -------
        ImageData
            A new image in ``[0, 1]``, geometry, units and labels intact, with
            ``normalize(...)`` appended to ``.ops``.  Non-finite pixels stay
            non-finite.

        Examples
        --------
        >>> faint = velocity.display.normalize(stretch="log", percentiles=(1, 99))  # doctest: +SKIP
        >>> faint.display.draw(cmap="inferno")  # doctest: +SKIP

        Notes
        -----
        The free :func:`~pynbodyext.imaging.image.smooth.normalize` maps a plain array to
        an array; this method maps an image to an image, so it can be chained.
        """
        stretched = normalize(
            self.data, vmin=vmin, vmax=vmax, stretch=stretch, percentiles=percentiles, asinh_a=asinh_a
        )
        params = {"vmin": vmin, "vmax": vmax, "stretch": stretch, "percentiles": percentiles}
        if stretch == "asinh":
            params["asinh_a"] = asinh_a
        return self.derive(stretched, "normalize", params)

    def to_rgba(
        self,
        cmap: str | Colormap | None = None,
        *,
        vmin: float | None = None,
        vmax: float | None = None,
        stretch: str = "linear",
        percentiles: tuple[float, float] | None = None,
        norm: Normalize | str | None = None,
        alpha: float | ArrayLike | None = None,
        bad: str | tuple[float, ...] | None = None,
    ) -> np.ndarray:
        """Map this image's values to an ``(ny, nx, 4)`` RGBA array.

        For writing a figure to a file, compositing by hand, or handing the image to
        another library.

        Parameters
        ----------
        cmap : str or Colormap, optional
            Colour map; the SAURON velocity map by default (``cmap="sauron"``).
        vmin, vmax : float, optional
            Limits; default to the data range, or to *percentiles*.
        stretch : {"linear", "sqrt", "log", "asinh", "hist"}, default: "linear"
            Display stretch, as in :meth:`normalize`.
        percentiles : (float, float), optional
            Limits as percentiles, e.g. ``(1, 99)``.
        norm : matplotlib.colors.Normalize or str, optional
            A ready-made scale — ``LogNorm(...)`` or ``"log"`` — used instead of
            ``vmin``/``vmax``/``stretch``.
        alpha : float or array_like, optional
            Constant opacity, or a per-pixel alpha array.
        bad : color, optional
            Colour for non-finite pixels; fully transparent by default.

        Returns
        -------
        numpy.ndarray
            Float RGBA image.

        Examples
        --------
        >>> rgba = density.display.to_rgba(cmap="inferno", vmin=1e-3, vmax=1e2)  # doctest: +SKIP
        """
        cmaps = _plot().cmaps
        return cmaps.to_rgba(
            self.data,
            cmaps.sauron_cmap if cmap is None else cmap,
            vmin=vmin,
            vmax=vmax,
            stretch=stretch,
            percentiles=percentiles,
            norm=norm,
            alpha=alpha,
            bad=bad,
        )

    def draw(
        self,
        ax: Axes | None = None,
        *,
        colorbar: bool | str = False,
        colorbar_kwargs: dict[str, Any] | None = None,
        aspect: str | float | None = None,
        symmetric: bool = False,
        norm: Normalize | str | None = None,
        log: bool = False,
        vmin: float | None = None,
        vmax: float | None = None,
        **kwargs: Any,
    ) -> AxesImage | QuadMesh:
        """Draw the image, picking the artist that suits the bin spacing.

        The everyday call: evenly spaced bins are drawn with ``imshow``, uneven ones
        with ``pcolormesh``, so a logarithmic or quantile grid is never forced onto a
        regular pixel grid.

        Parameters
        ----------
        ax : matplotlib.axes.Axes, optional
            Axes to draw on; a new figure is created when omitted.
        colorbar : bool or {"right", "left", "top", "bottom"}, default: False
            Add a colour bar docked to that side, labelled from the image's ``label``
            and ``units``.
        colorbar_kwargs : dict, optional
            Colour bar options such as location, size and padding, e.g. ``{"size": "8%", "pad": 0.1}``.
        aspect : optional
            Axes aspect, e.g. ``"auto"``.
        symmetric : bool, default: False
            Centre the colour scale on zero — the right choice for a velocity map.
            Ignored when ``vmin``/``vmax`` are given, and refused together with a
            logarithmic scale.
        norm : matplotlib.colors.Normalize or str, optional
            A colour scale, e.g. ``LogNorm()`` or ``"log"``; an alternative to
            ``log=True``.
        log : bool, default: False
            Draw on a logarithmic colour scale over the positive values — the right
            choice for a map that spans decades, such as a density.
        vmin, vmax : float, optional
            Limits for the linear or logarithmic scale. Setting either limit
            disables symmetry. A linear norm instance controls its own limits.
        **kwargs
            Forwarded to the artist, e.g. ``cmap``; see
            :func:`~pynbodyext.plot.image.display.draw_image`.

        Returns
        -------
        matplotlib.image.AxesImage or matplotlib.collections.QuadMesh
            The artist.

        Examples
        --------
        >>> density.display.draw(cmap="inferno", log=True, colorbar="bottom")  # doctest: +SKIP
        >>> velocity.display.draw(symmetric=True, colorbar=True)  # doctest: +SKIP
        """
        drawing = _plot().display
        vmin, vmax = drawing._image_limits(self.data, vmin, vmax, symmetric=symmetric, norm=norm, log=log)
        return drawing.draw_image(
            self.image,
            ax=ax,
            colorbar=colorbar,
            colorbar_kwargs=colorbar_kwargs,
            aspect=aspect,
            norm=norm,
            log=log,
            vmin=vmin,
            vmax=vmax,
            **kwargs,
        )

    def imshow(
        self,
        ax: Axes | None = None,
        *,
        colorbar: bool | str = False,
        colorbar_kwargs: dict[str, Any] | None = None,
        aspect: str | float | None = None,
        symmetric: bool = False,
        norm: Normalize | str | None = None,
        log: bool = False,
        vmin: float | None = None,
        vmax: float | None = None,
        **kwargs: Any,
    ) -> AxesImage:
        """Draw the image with ``imshow``; requires evenly spaced bins.

        Use this when the artist matters (a pixel image rather than a mesh);
        :meth:`draw` picks between the two for you.

        Parameters
        ----------
        ax : matplotlib.axes.Axes, optional
            Axes to draw on; a new figure is created when omitted.
        colorbar : bool or {"right", "left", "top", "bottom"}, default: False
            Add a colour bar docked to that side.
        colorbar_kwargs : dict, optional
            Colour bar options such as location, size and padding.
        aspect : optional
            Axes aspect, e.g. ``"auto"``.
        symmetric : bool, default: False
            Centre the colour scale on zero, for a velocity-like map.
        norm : matplotlib.colors.Normalize or str, optional
            A colour scale, e.g. ``LogNorm()`` or ``"log"``; an alternative to
            ``log=True``.
        log : bool, default: False
            Draw on a logarithmic colour scale over the positive values, for a map
            that spans decades.
        vmin, vmax : float, optional
            Limits for the linear or logarithmic scale. Setting either limit
            disables symmetry. A linear norm instance controls its own limits.
        **kwargs
            Forwarded to ``matplotlib.axes.Axes.imshow``.  The image's own ``extent``
            and ``origin="lower"`` are supplied unless overridden.

        Returns
        -------
        matplotlib.image.AxesImage
            The artist.

        Examples
        --------
        >>> velocity.display.imshow(cmap="sauron", symmetric=True, colorbar=True)  # doctest: +SKIP

        See Also
        --------
        pcolormesh, draw :
            The bins-aware alternative, and the auto-choosing call.
        :func:`~pynbodyext.plot.image.display.draw_imshow` :
            The array-level form.
        """
        drawing = _plot().display
        vmin, vmax = drawing._image_limits(self.data, vmin, vmax, symmetric=symmetric, norm=norm, log=log)
        return drawing.draw_imshow(
            self.image,
            ax=ax,
            colorbar=colorbar,
            colorbar_kwargs=colorbar_kwargs,
            aspect=aspect,
            norm=norm,
            log=log,
            vmin=vmin,
            vmax=vmax,
            **kwargs,
        )

    def pcolormesh(
        self,
        ax: Axes | None = None,
        *,
        colorbar: bool | str = False,
        colorbar_kwargs: dict[str, Any] | None = None,
        aspect: str | float | None = None,
        symmetric: bool = False,
        norm: Normalize | str | None = None,
        log: bool = False,
        vmin: float | None = None,
        vmax: float | None = None,
        shading: str = "flat",
        **kwargs: Any,
    ) -> QuadMesh:
        """Draw the image as quadrilateral cells, one per bin.

        The right call for bins that are not evenly spaced (logarithmic, quantile or
        explicit edges): every cell is drawn where it really is.

        Parameters
        ----------
        ax : matplotlib.axes.Axes, optional
            Axes to draw on; a new figure is created when omitted.
        colorbar : bool or {"right", "left", "top", "bottom"}, default: False
            Add a colour bar docked to that side.
        colorbar_kwargs : dict, optional
            Colour bar options such as location, size and padding.
        aspect : optional
            Axes aspect, e.g. ``"auto"``.
        symmetric : bool, default: False
            Centre the colour scale on zero.
        norm : matplotlib.colors.Normalize or str, optional
            A colour scale, e.g. ``LogNorm()`` or ``"log"``; an alternative to
            ``log=True``.
        log : bool, default: False
            Draw on a logarithmic colour scale over the positive values.
        vmin, vmax : float, optional
            Limits for the linear or logarithmic scale. Setting either limit
            disables symmetry. A linear norm instance controls its own limits.
        shading : str, default: "flat"
            Matplotlib shading mode; ``"flat"`` pairs the data with the given edges.
        **kwargs
            Forwarded to ``matplotlib.axes.Axes.pcolormesh``.

        Returns
        -------
        matplotlib.collections.QuadMesh
            The artist.

        Examples
        --------
        >>> logarithmic_bins.display.pcolormesh(cmap="inferno", log=True)  # doctest: +SKIP

        See Also
        --------
        :func:`~pynbodyext.plot.image.display.draw_pcolormesh` :
            The array-level form.
        """
        drawing = _plot().display
        vmin, vmax = drawing._image_limits(self.data, vmin, vmax, symmetric=symmetric, norm=norm, log=log)
        return drawing.draw_pcolormesh(
            self.image,
            ax=ax,
            colorbar=colorbar,
            colorbar_kwargs=colorbar_kwargs,
            aspect=aspect,
            norm=norm,
            log=log,
            vmin=vmin,
            vmax=vmax,
            shading=shading,
            **kwargs,
        )

    def contour(
        self,
        ax: Axes | None = None,
        *,
        levels: int | Sequence[float] = 8,
        filled: bool = False,
        colorbar: bool | str = False,
        colorbar_kwargs: dict[str, Any] | None = None,
        aspect: str | float | None = None,
        symmetric: bool = False,
        count: int = 6,
        norm: Normalize | str | None = None,
        log: bool = False,
        vmin: float | None = None,
        vmax: float | None = None,
        **kwargs: Any,
    ) -> ContourSet:
        """Draw contour lines (or ``filled=True`` bands) on the image's own grid.

        Levels sit on the bin centres, so they land on the right pixels for unevenly
        spaced bins too; pass the same ``ax`` as :meth:`draw` to overlay them on the
        map.

        Parameters
        ----------
        ax : matplotlib.axes.Axes, optional
            Axes to draw on; pass the one holding the image to overlay.
        levels : int or array_like, default: 8
            Number of levels, or the levels themselves — e.g. ``[-200, 0, 200]`` to
            mark zero crossings.  On a logarithmic scale an integer counts intervals,
            spaced geometrically.
        filled : bool, default: False
            Fill the bands (``contourf``) instead of drawing lines.
        colorbar : bool or {"right", "left", "top", "bottom"}, default: False
            Add a colour bar docked to that side.
        colorbar_kwargs : dict, optional
            Colour bar options such as location, size and padding.
        aspect : optional
            Axes aspect, e.g. ``"auto"``.
        symmetric : bool, default: False
            Place the levels symmetrically about zero, *count* on each side — the
            right choice for a velocity map.
        count : int, default: 6
            How many levels on each side of zero when *symmetric* is set.
        norm : matplotlib.colors.Normalize or str, optional
            A colour scale for the lines or bands, e.g. ``LogNorm()`` or ``"log"``; an
            alternative to ``log=True``.
        log : bool, default: False
            Space the levels geometrically and colour them on a logarithmic scale.
        vmin, vmax : float, optional
            Limits of the logarithmic scale, and therefore of the levels.
        **kwargs
            Forwarded to ``contour``/``contourf``: ``colors``, ``linewidths``,
            ``cmap``…

        Returns
        -------
        matplotlib.contour.ContourSet
            The artist, which :meth:`add_colorbar` accepts directly.

        Examples
        --------
        >>> map_image.display.draw(ax=ax, cmap="inferno")  # doctest: +SKIP
        >>> velocity.display.contour(ax=ax, symmetric=True, colors="w")  # doctest: +SKIP
        >>> density.display.contour(log=True, levels=5)  # doctest: +SKIP

        See Also
        --------
        :func:`~pynbodyext.plot.image.display.draw_contour` :
            The array-level form.
        """
        drawing = _plot().display
        drawing.reject_log_and_symmetric(symmetric, log, norm)
        if symmetric and "levels" not in kwargs:
            limit = float(np.nanmax(np.abs(self.data)))
            levels = np.linspace(-limit, limit, 2 * count + 1).tolist()
        return drawing.draw_contour(
            self.image,
            ax=ax,
            levels=levels,
            filled=filled,
            colorbar=colorbar,
            colorbar_kwargs=colorbar_kwargs,
            aspect=aspect,
            norm=norm,
            log=log,
            vmin=vmin,
            vmax=vmax,
            **kwargs,
        )

    def add_colorbar(
        self,
        mappable: Artist | ImageData | AdaptiveMap | None = None,
        ax: Axes | None = None,
        *,
        loc: str = "right",
        size: str = "5%",
        pad: float = 0.05,
        label: str | None = None,
        label_pad: float = 2.0,
        tick_label_size: float = 10.0,
        norm: Normalize | str | None = None,
        log: bool = False,
        vmin: float | None = None,
        vmax: float | None = None,
        **kwargs: Any,
    ) -> Colorbar:
        """Dock a colour bar to the panel showing this image.

        Parameters
        ----------
        mappable : artist, ImageData or AdaptiveMap, optional
            What the bar describes.  Defaults to this image: the artist already drawn
            from it in *ax* is used when there is one, so a bar can be added *after*
            drawing.
        ax : matplotlib.axes.Axes, optional
            Panel to dock to; defaults to the artist's axes, then the current axes.
        loc : {"right", "left", "top", "bottom"}, default: "right"
            Side of the panel to dock to; top and bottom give a horizontal bar.
        size : str, default: "5%"
            Thickness of the bar relative to the panel.
        pad : float, default: 0.05
            Gap between the panel and the bar, in inches.
        label : str, optional
            Axis label of the bar; defaults to the image's ``label`` and ``units``.
        label_pad : float, default: 2.0
            Padding between the ticks and their labels.
        tick_label_size : float, default: 10.0
            Font size of the tick labels.
        norm : matplotlib.colors.Normalize or str, optional
            Colour scale for a bar built from an image, e.g. ``LogNorm()`` or
            ``"log"``.  A drawn artist brings its own.
        log : bool, default: False
            Build a logarithmic bar over the positive values (or *vmin*/*vmax*); it
            must agree with the artist when one is given.
        vmin, vmax : float, optional
            Limits for that logarithmic scale.
        **kwargs
            Forwarded to ``Figure.colorbar``, e.g. ``format`` or ``ticks``.

        Returns
        -------
        matplotlib.colorbar.Colorbar
            The colour bar.

        Examples
        --------
        >>> density.display.draw(cmap="inferno")  # doctest: +SKIP
        >>> density.display.add_colorbar(loc="bottom", size="6%")  # doctest: +SKIP
        """
        return _plot().display.add_colorbar(
            self.image if mappable is None else mappable,
            ax=ax,
            loc=loc,
            size=size,
            pad=pad,
            label=label,
            label_pad=label_pad,
            tick_label_size=tick_label_size,
            norm=norm,
            log=log,
            vmin=vmin,
            vmax=vmax,
            **kwargs,
        )


register_ops("display", DisplayOps)
