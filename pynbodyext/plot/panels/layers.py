"""Draw measured maps, registered screen layers and annotations on a single panel."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Self

import numpy as np
from pynbody import units

from pynbodyext.imaging.image import ImageData, LICCache, RGBImage, line_integral_convolution
from pynbodyext.imaging.image._arrays import value_limits
from pynbodyext.imaging.registration import check_edges, converted_pixels, factor
from pynbodyext.plot.image.cmaps import _resolve_cmap
from pynbodyext.plot.image.display import _draw_rgb
from pynbodyext.util.arrays import scalar_in_units

from .colorbars import colorbar
from .insets import detector_region, inset_axes, rectangle, show_region

if TYPE_CHECKING:
    from collections.abc import Mapping

    from matplotlib.axes import Axes
    from matplotlib.collections import QuadMesh
    from matplotlib.colorbar import Colorbar
    from matplotlib.image import AxesImage

    from pynbodyext.imaging.image._types import MaskLike

    from .insets import Region


def draw_artist(
    ax: Axes, image: ImageData | RGBImage, cmap: Any = None, norm: Any = None, **kwargs: Any
) -> AxesImage | QuadMesh:
    """Preserve explicit viewports and inverted axes through imshow or pcolormesh."""
    xlim = None if ax.get_autoscalex_on() else ax.get_xlim()
    ylim = None if ax.get_autoscaley_on() else ax.get_ylim()
    reverse_x, reverse_y = ax.xaxis_inverted(), ax.yaxis_inverted()
    artist: AxesImage | QuadMesh
    if isinstance(image, RGBImage):
        artist = _draw_rgb(ax, image, **kwargs)
    else:
        artist = image.display.draw(ax=ax, norm=norm, cmap=cmap, aspect="equal", **kwargs)
        if not image.uniform:
            ax.autoscale_view()
    if xlim is not None:
        ax.set_xlim(xlim)
    elif reverse_x:
        ax.xaxis.set_inverted(True)
    if ylim is not None:
        ax.set_ylim(ylim)
    elif reverse_y:
        ax.yaxis.set_inverted(True)
    ax.set_autoscale_on(False)
    return artist


@dataclass(frozen=True, eq=False)
class Panel:
    """One displayed image with access to its registered measurement layers.

    Attributes
    ----------
    ax : Axes
        Matplotlib axes holding this layer.
    artist : Artist
        Matplotlib artist for the displayed data.
    image : ImageData | RGBImage
        Scalar or RGB image represented by the layer.
    field : str
        Name of the measured layer.
    _images : Mapping[str, ImageData | RGBImage]
        Source image mapping available for overlays.
    indicator : Artist, optional
        Optional inset marker.

    See Also
    --------
    draw : Obtain named panels on a regular grid or mosaic.

    Notes
    -----
    Use detector coordinates for overlays and axes fractions for inset placement.
    Reusing an existing image in a magnified inset preserves its pixel sampling.
    Scalar data remain accessible through image.data.

    Examples
    --------
    Use a scalar image with a temperature field in K.

    >>> from pynbodyext.plot.panels import Panel
    >>> import numpy as np
    >>> from pynbodyext.plot.panels import draw
    >>> p = draw({"T": image})["T"]
    >>> assert isinstance(p, Panel) and np.array_equal(p.image.data, image.data)
    """

    ax: Any
    artist: Any
    image: ImageData | RGBImage
    field: str
    _images: Mapping[str, ImageData | RGBImage]
    indicator: Any = None

    def colorbar(
        self, *, bounds: Region | None = None, cax: Axes | None = None, location: str = "top", **kwargs: Any
    ) -> Colorbar:
        """Add a bar in axes fractions or a dedicated cax using this panel's actual artist."""
        if isinstance(self.image, RGBImage):
            raise ValueError("RGB panels have no scalar colour scale.")
        unit = self.image.units
        kwargs.setdefault("label", "" if unit is None else str(unit))
        return colorbar(self.artist, bounds=bounds, cax=cax, location=location, **kwargs)

    def _image(self, value: str | ImageData) -> ImageData:
        image = self._images[value] if isinstance(value, str) else value
        if not isinstance(image, ImageData):
            raise TypeError("Pass an ImageData or a measured field name.")
        if image.shape != self.image.shape:
            raise ValueError("Layer and panel must have the same image shape.")
        check_edges(
            image,
            (self.image.x_edges, self.image.y_edges),
            (self.image.x_units, self.image.y_units),
            self.image.conversion_context,
        )
        return image

    def _physical(self) -> None:
        img = self.image
        if img.extent is None or img.x_units is None or img.y_units is None:
            raise ValueError("Physical layers require edges and length units on both axes.")
        factor(img.x_units, "kpc", img.conversion_context)
        if not np.isclose(factor(img.x_units, img.y_units, img.conversion_context), 1.0, rtol=1e-12, atol=0):
            raise ValueError("Use the same length unit on both axes for physical layers.")

    def _length(self, value: Any) -> float:
        self._physical()
        try:
            length = scalar_in_units(value, self.image.x_units, "length", **self.image.conversion_context)
        except units.UnitsException as exc:
            raise ValueError("Supply a length in compatible physical units.") from exc
        if length <= 0:
            raise ValueError("Length must be positive.")
        return length

    def labels(self, *, x: str | None = None, y: str | None = None, title: str | None = None) -> tuple[Any, ...]:
        """Set the requested axis labels and title and return their Text artists."""
        setters = ((x, self.ax.set_xlabel), (y, self.ax.set_ylabel), (title, self.ax.set_title))
        return tuple(setter(label) for label, setter in setters if label is not None)

    def ticks(self, **kwargs: Any) -> Any:
        """Apply Matplotlib tick_params and return the axes for locator and formatter changes."""
        self.ax.tick_params(**kwargs)
        return self.ax

    def text(self, label: str, *, at: tuple[float, float] = (0.04, 0.96), coords: str = "axes", **kwargs: Any) -> Any:
        """Draw text at axes or figure fractions, detector data coordinates or pixel indices."""
        transforms = {"axes": self.ax.transAxes, "figure": self.ax.figure.transFigure, "data": self.ax.transData}
        if coords == "pixel":
            x, y = at
            if any(
                isinstance(i, bool) or not isinstance(i, (int, np.integer)) or not 0 <= i < n
                for i, n in zip(at, self.image.shape[::-1], strict=True)
            ):
                raise ValueError("Use a valid integer (x, y) pixel.")
            at = self.image.x_centers[int(x)], self.image.y_centers[int(y)]
            coords = "data"
        if coords not in transforms:
            raise ValueError("Choose axes, figure, data or pixel coordinates.")
        kwargs.setdefault("va", "top")
        kwargs.setdefault("color", "white")
        return self.ax.text(*at, label, transform=transforms[coords], **kwargs)

    def box(self, roi: Region, **kwargs: Any) -> Any:
        """Draw a rectangle spanning (xmin, xmax, ymin, ymax) in displayed data coordinates."""
        from matplotlib.patches import Rectangle

        x, y, width, height = rectangle(detector_region(self.image, roi))
        kwargs.setdefault("fill", False)
        if "color" not in kwargs:
            kwargs.setdefault("edgecolor", "white")
        return self.ax.add_patch(Rectangle((x, y), width, height, **kwargs))

    def inset(self, roi: Region, *, bounds: Region | None = None, ax: Any = None, indicator: bool = False) -> Self:
        """Show a region of these measured pixels, preserving the original scale.

        Pass (xmin, xmax, ymin, ymax) in parent data coordinates. Supply
        (left, bottom, width, height) in parent axes fractions or an existing
        independent axes. The child panel exposes the optional indicator.
        """
        region = detector_region(self.image, roi)
        return self._inset(region, bounds, ax, indicator, self.image, region)

    def _inset(
        self, roi: Region, bounds: Region | None, ax: Any, indicator: bool, image: ImageData | RGBImage, local: Region
    ) -> Self:
        child = inset_axes(self.ax, self.image, roi, bounds, ax)
        artist = draw_artist(child, image, self.artist.get_cmap(), self.artist.norm)
        mark = show_region(self.ax, child, roi, local, indicator)
        return replace(self, ax=child, artist=artist, image=image, indicator=mark)

    def scalebar(self, length: Any, *, loc: str = "lower right", **kwargs: Any) -> Any:
        """Add a physical horizontal scale.

        Bare lengths use the displayed x unit.
        """
        from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar

        width = self._length(length)
        assert self.image.x_edges is not None
        left, right = sorted(self.ax.get_xlim())
        visible = min(self.image.x_edges[-1], right) - max(self.image.x_edges[0], left)
        if width > visible:
            raise ValueError("Scale bar exceeds the visible width of the image.")
        kwargs.setdefault("color", "white")
        kwargs.setdefault("frameon", False)
        label = length if isinstance(length, str) else f"{width:g} {self.image.x_units}"
        bar = AnchoredSizeBar(self.ax.transData, width, label, loc, **kwargs)
        self.ax.add_artist(bar)
        return bar

    def aperture(self, radius: Any, *, center: Any = (0, 0), **kwargs: Any) -> Any:
        """Draw a projected circular aperture.

        Bare detector coordinates use the displayed length unit.
        """
        from matplotlib.patches import Circle

        r = self._length(radius)
        if units.has_unit(center):
            center = center.in_units(self.image.x_units, **self.image.conversion_context)
        xy = np.asarray(center)
        if xy.shape != (2,) or xy.dtype.kind not in "iuf" or not np.isfinite(xy).all():
            raise ValueError("Use a finite pair of detector coordinates.")
        kwargs.setdefault("fill", False)
        if "color" not in kwargs:
            kwargs.setdefault("edgecolor", "white")
        circle = Circle(tuple(xy), r, **kwargs)
        self.ax.add_patch(circle)
        return circle

    def contour(self, field: str | ImageData, **kwargs: Any) -> Any:
        """Draw registered contours in the overlaid field's own value units."""
        img = self._image(field)
        if isinstance(self.image, RGBImage):
            aligned = ImageData(
                img.data,
                units=img.units,
                label=img.label,
                x_edges=self.image.x_edges,
                y_edges=self.image.y_edges,
                x_units=self.image.x_units,
                y_units=self.image.y_units,
                conversion_context=self.image.conversion_context,
            )
        else:
            aligned = self.image.with_data(img.data, units=img.units, label=img.label)
        return aligned.display.contour(ax=self.ax, **kwargs)

    def _components(
        self, u: str | ImageData, v: str | ImageData, w: str | ImageData | None
    ) -> tuple[np.ndarray, np.ndarray]:
        if w is not None:
            raise ValueError("Use two screen components or a viz panel with a registered camera.")
        first, second = self._component_pair(u, v)
        return first.data, second

    def _component_pair(self, u: str | ImageData, v: str | ImageData) -> tuple[ImageData, np.ndarray]:
        if not np.isclose(factor(self.image.x_units, self.image.y_units, self.image.conversion_context), 1.0):
            raise ValueError("Vector layers require equal axis units.")
        first, second = self._image(u), self._image(v)
        return first, converted_pixels(second, first.units, first.conversion_context)

    def vectors(
        self, u: str | ImageData, v: str | ImageData, w: str | ImageData | None = None, *, step: int = 1, **kwargs: Any
    ) -> Any:
        """Draw arrows every step pixels.

        Pass two screen components or three xyz maps with common support.
        """
        if isinstance(step, bool) or not isinstance(step, (int, np.integer)) or step < 1:
            raise ValueError("Use a positive integer spacing in pixels.")
        dx, dy = self._components(u, v, w)
        kwargs.setdefault("angles", "xy")
        _resolve_cmap(kwargs)
        kwargs.setdefault("color", "white")
        dx, dy = dx[::step, ::step], dy[::step, ::step]
        if not np.any(np.isfinite(dx) & np.isfinite(dy) & ((dx != 0) | (dy != 0))):
            # Matplotlib's default scale divides by the mean arrow length.
            kwargs.setdefault("scale", 1.0)
        return self.ax.quiver(self.image.x_centers[::step], self.image.y_centers[::step], dx, dy, **kwargs)

    def streamlines(
        self, u: str | ImageData, v: str | ImageData, w: str | ImageData | None = None, **kwargs: Any
    ) -> Any:
        """Trace the two-dimensional field on a uniform detector, optionally projecting xyz first."""
        if not self.image.uniform or min(self.image.shape) < 2:
            raise ValueError("Streamlines require at least two pixels per axis on a uniform grid.")
        dx, dy = self._components(u, v, w)
        kwargs.setdefault("color", "white")
        _resolve_cmap(kwargs)
        return self.ax.streamplot(self.image.x_centers, self.image.y_centers, dx, dy, **kwargs)

    def lic(
        self,
        u: str | ImageData,
        v: str | ImageData,
        w: str | ImageData | None = None,
        *,
        steps: int = 16,
        step: float = 1.0,
        method: str = "classic",
        kernel: str | None = None,
        density: float | None = None,
        seed: int = 0,
        mask: MaskLike = None,
        cache: LICCache | None = None,
        alpha: float = 0.35,
    ) -> AxesImage:
        """Overlay a grayscale line integral convolution on a uniform detector.

        Parameters
        ----------
        u, v : str or ImageData
            Registered horizontal and vertical maps or their field names.
        w : str or ImageData, optional
            Supply all three Cartesian components in x, y, z order to project
            them with the panel's orthographic camera. Use common support.
        steps : int, default 16
            Number of integration steps on each side of the pixel.
        step : float, default 1
            Step length in pixels, greater than zero and at most one.
        method : {"classic", "fast", "enhanced", "olic", "frolic"}, default "classic"
            Direct, shared-streamline, enhanced or oriented texture generation.
        kernel : {"hann", "box"} or None, optional
            Symmetric window, default Hann. Omit for oriented methods.
        density : float or None, optional
            Droplet probability in (0, 1] for olic and frolic, default 0.005.
        seed : int, default 0
            Nonnegative random seed for the noise texture.
        mask : array-like or ImageData, optional
            True selects detector pixels for integration.
        cache : LICCache, optional
            Reuse native paths across overlays with the same geometry.
        alpha : float, default 0.35
            Overlay opacity from zero to one.

        Returns
        -------
        matplotlib.image.AxesImage
            Separate texture artist with transparent missing pixels.

        Notes
        -----
        The symmetric methods show orientation, while olic and frolic brighten
        downstream. Fit contrast to the 2nd and 98th finite percentiles of
        the texture and keep the colour bar on the original measurement.

        Examples
        --------
        >>> import numpy as np
        >>> from pynbodyext.imaging.image import ImageData
        >>> from pynbodyext.plot.panels import draw
        >>> field = ImageData(np.ones((6, 8)))
        >>> panel = draw({"gas": field})["gas"]
        >>> assert panel.lic(field, field).axes is panel.ax
        """
        dx, dy = self._components(u, v, w)
        # Components now share a value unit. Draw in the panel's coordinates
        # even when the measured components use different detector units.
        horizontal = ImageData(
            dx,
            extent=self.image.extent,
            x_edges=self.image.x_edges,
            y_edges=self.image.y_edges,
            x_units=self.image.x_units,
            y_units=self.image.y_units,
            conversion_context=self.image.conversion_context,
        )
        texture = line_integral_convolution(
            horizontal,
            horizontal.with_data(dy),
            steps=steps,
            step=step,
            method=method,
            kernel=kernel,
            density=density,
            seed=seed,
            mask=mask,
            cache=cache,
        )
        low, high = value_limits(texture.data, percentiles=(2, 98))
        if high == low and method in ("olic", "frolic"):
            low, high = value_limits(texture.data)
        region = self.artist.get_alpha()
        return texture.display.imshow(
            ax=self.ax,
            aspect=self.ax.get_aspect(),
            cmap="gray",
            interpolation="nearest",
            vmin=low,
            vmax=high,
            alpha=alpha * region if isinstance(region, np.ndarray) else alpha,
        )
