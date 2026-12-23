"""Attach geometry-aware Matplotlib layers to one measured image."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from pynbody import units

from pynbodyext.plot.image import ImageData
from pynbodyext.plot.image.cmaps import _resolve_cmap
from pynbodyext.util.arrays import lengths_in_kpc, physical_unit, scalar_in_units

if TYPE_CHECKING:
    from collections.abc import Mapping

    from pynbodyext.util.camera import Camera


def _factor(
    source: Any, target: Any, context: dict[str, float], target_context: dict[str, float] | None = None
) -> float:
    """Convert known quantities or leave two unlabeled axes in the same native frame."""
    if isinstance(source, units.NoUnit):
        source = None
    if isinstance(target, units.NoUnit):
        target = None
    if source is None and target is None:
        return 1.0
    if source is None or target is None:
        raise ValueError("Cannot combine missing and explicit units.")
    try:
        if target_context is not None and target_context != context:
            # A direct ratio cancels a and h even when they refer to different snapshots.
            reference = physical_unit(units.Unit(target))
            scale = float(units.Unit(source).ratio(reference, **context))
            scale /= float(units.Unit(target).ratio(reference, **target_context))
        else:
            scale = float(units.Unit(source).ratio(target, **context))
    except (units.UnitsException, ValueError, KeyError, ArithmeticError) as exc:
        raise ValueError(f"Incompatible units: {source} and {target}.") from exc
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Unit conversion must have a finite positive scale.")
    return scale


def _check_edges(
    image: ImageData,
    edges: tuple[Any, Any],
    axis_units: tuple[Any, Any],
    target_context: dict[str, float] | None = None,
) -> None:
    for current, src, expected, target in zip(
        (image.x_edges, image.y_edges), (image.x_units, image.y_units), edges, axis_units, strict=True
    ):
        if (current is None) != (expected is None):
            raise ValueError("Image and target grid must both specify pixel edges.")
        scale = _factor(src, target, image.conversion_context, target_context)
        if current is not None and (
            current.shape != np.shape(expected)
            or not np.allclose(current * scale, np.asarray(expected), rtol=1e-12, atol=0)
        ):
            raise ValueError("Image pixel edges do not match the target grid.")


@dataclass(frozen=True, eq=False)
class Panel:
    """One displayed image and its registered layers. Obtain a panel by name from a PanelGrid."""

    ax: Any
    artist: Any
    image: ImageData
    camera: Camera | None
    _images: Mapping[str, ImageData]

    def _image(self, value: str | ImageData) -> ImageData:
        image = self._images[value] if isinstance(value, str) else value
        if not isinstance(image, ImageData):
            raise TypeError("Pass an ImageData or a measured field name.")
        if image.shape != self.image.shape:
            raise ValueError("Layer and panel must have the same image shape.")
        _check_edges(
            image,
            (self.image.x_edges, self.image.y_edges),
            (self.image.x_units, self.image.y_units),
            self.image.conversion_context,
        )
        return image

    def _orthographic(self) -> None:
        if self.camera is not None and self.camera.projection != "orthographic":
            raise ValueError("This layer requires an orthographic detector.")

    def _physical(self) -> None:
        self._orthographic()
        img = self.image
        if img.extent is None or img.x_units is None or img.y_units is None:
            raise ValueError("Physical layers require edges and length units on both axes.")
        _factor(img.x_units, "kpc", img.conversion_context)
        if not np.isclose(_factor(img.x_units, img.y_units, img.conversion_context), 1.0, rtol=1e-12, atol=0):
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

    def text(self, label: str, *, at: tuple[float, float] = (0.04, 0.96), **kwargs: Any) -> Any:
        """Add text at an axes fraction, e.g. a redshift or snapshot time."""
        kwargs.setdefault("va", "top")
        kwargs.setdefault("color", "white")
        return self.ax.text(*at, label, transform=self.ax.transAxes, **kwargs)

    def scalebar(self, length: Any, *, loc: str = "lower right", **kwargs: Any) -> Any:
        """Add a physical horizontal scale. Bare lengths use the displayed x unit."""
        from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar

        width = self._length(length)
        assert self.image.x_edges is not None
        if width > np.ptp(self.image.x_edges):
            raise ValueError("Scale bar exceeds the width of the image.")
        kwargs.setdefault("color", "white")
        kwargs.setdefault("frameon", False)
        label = length if isinstance(length, str) else f"{width:g} {self.image.x_units}"
        bar = AnchoredSizeBar(self.ax.transData, width, label, loc, **kwargs)
        self.ax.add_artist(bar)
        return bar

    def aperture(self, radius: Any, *, center: Any = (0, 0), **kwargs: Any) -> Any:
        """Draw a projected circular aperture. Bare detector coordinates use the displayed length unit."""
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

    def _project(self, positions: Any) -> tuple[np.ndarray, np.ndarray]:
        if self.camera is None:
            raise ValueError("Projected markers require a camera.")
        self._physical()
        xyz = lengths_in_kpc(positions)
        if xyz.ndim != 2 or xyz.shape[1] != 3:
            raise ValueError("Supply positions with shape (n, 3).")
        cam = self.camera
        delta = xyz - cam.center
        xy = delta @ np.column_stack((cam.horizontal, cam.vertical))
        xy *= _factor("kpc", self.image.x_units, self.image.conversion_context)
        assert self.image.extent is not None
        xmin, xmax, ymin, ymax = self.image.extent
        keep = (
            (np.abs(delta @ cam.normal) <= cam.depth / 2)
            & (xy[:, 0] >= xmin)
            & (xy[:, 0] <= xmax)
            & (xy[:, 1] >= ymin)
            & (xy[:, 1] <= ymax)
        )
        return xy[keep], keep

    def particles(self, positions: Any, **kwargs: Any) -> Any:
        """Scatter world positions inside the slab and detector. Bare xyz positions are kpc."""
        from matplotlib.colors import is_color_like

        xy, keep = self._project(positions)
        colors = ("color", "facecolor", "facecolors", "edgecolor", "edgecolors")
        for key in ("s", "c", "alpha", "linewidth", "linewidths", *colors):
            if key not in kwargs or (key in colors and is_color_like(kwargs[key])):
                continue
            if np.shape(kwargs[key])[:1] == keep.shape:
                values = np.asanyarray(kwargs[key])[keep]
                # Matplotlib checks array alpha by computing its minimum and maximum.
                kwargs[key] = None if key == "alpha" and not values.size else values
        if not {"c", "color", "facecolor", "facecolors"}.intersection(kwargs):
            kwargs["color"] = "white"
        kwargs.setdefault("s", 4)
        _resolve_cmap(kwargs)
        return self.ax.scatter(xy[:, 0], xy[:, 1], **kwargs)

    def halos(self, positions: Any, radii: Any, **kwargs: Any) -> list[Any]:
        """Draw one circle per visible halo centre. Bare xyz positions and radii are kpc."""
        xy, keep = self._project(positions)
        radius = lengths_in_kpc(radii)
        if radius.shape != keep.shape or (radius <= 0).any():
            raise ValueError("Supply one positive halo radius per position.")
        r = radius[keep] * _factor("kpc", self.image.x_units, self.image.conversion_context)
        return [self.aperture(size, center=pos, **kwargs) for pos, size in zip(xy, r, strict=True)]

    def contour(self, field: str | ImageData, **kwargs: Any) -> Any:
        """Draw registered contours in the overlaid field's own value units."""
        img = self._image(field)
        aligned = self.image.with_data(img.data, units=img.units, label=img.label)
        return aligned.display.contour(ax=self.ax, **kwargs)

    def _components(
        self, u: str | ImageData, v: str | ImageData, w: str | ImageData | None
    ) -> tuple[np.ndarray, np.ndarray]:
        self._orthographic()
        if not np.isclose(_factor(self.image.x_units, self.image.y_units, self.image.conversion_context), 1.0):
            raise ValueError("Vector layers require equal axis units.")
        first = self._image(u)
        values = [first.data]
        for field in [v] if w is None else [v, w]:
            channel = self._image(field)
            scale = _factor(channel.units, first.units, channel.conversion_context, first.conversion_context)
            values.append(channel.data * scale)
        if w is None:
            return values[0], values[1]
        if self.camera is None:
            raise ValueError("Three Cartesian components require a camera.")
        xyz = np.stack(values, axis=-1)
        return xyz @ self.camera.horizontal, xyz @ self.camera.vertical

    def vectors(
        self, u: str | ImageData, v: str | ImageData, w: str | ImageData | None = None, *, step: int = 1, **kwargs: Any
    ) -> Any:
        """Draw arrows every step pixels. Pass two screen components or three xyz maps with common support."""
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
