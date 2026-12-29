"""Attach recorded camera geometry and world-coordinate overlays to measured panels."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Self

import numpy as np

from pynbodyext.imaging.image import ImageData
from pynbodyext.imaging.registration import check_edges, converted_pixels, factor
from pynbodyext.plot.image.cmaps import _resolve_cmap
from pynbodyext.plot.panels import Panel as ImagePanel
from pynbodyext.plot.panels.insets import detector_region
from pynbodyext.plot.panels.scales import convert
from pynbodyext.util.arrays import lengths_in_kpc
from pynbodyext.util.camera import Camera

if TYPE_CHECKING:
    from pynbodyext.calculate import Observation
    from pynbodyext.plot.panels.insets import Region

    from .tiles import TileWindow


def detector_images(source: Observation | TileWindow) -> dict[str, ImageData]:
    """Make maps and linear channels available together, preferring maps on a name collision."""
    images = dict(source.images)
    if source.bands is not None:
        for name, image in source.bands.items():
            images.setdefault(name, image)
    return images


def definition(source: Observation, field: str) -> tuple[Any, ...]:
    """Retain the selected output's recipe independently of the parent measurement."""
    if field in source.images:
        for output, statistic, column, weight in source.projections:
            if output == field:
                if source.geometry == "stellar":
                    frame = source["frame"]
                    pole = frame["axis"]
                    return (
                        source.geometry,
                        output,
                        statistic,
                        column,
                        weight,
                        source["membership"],
                        source["soft"],
                        source["sigma"],
                        source["min_effective"],
                        source["time"],
                        tuple(frame["center"]),
                        tuple(frame["bulk_velocity"]),
                        tuple(pole) if np.isfinite(pole).all() else None,
                        frame["box_size"],
                    )
                vectors = tuple(
                    (name, tuple(components))
                    for name, components in source.vectors
                    if column in {f"{name}.{axis}" for axis in ("horizontal", "vertical", "los")}
                )
                return source.geometry, "map", output, statistic, column, weight, vectors
    elif source.bands is not None and field in source.bands:
        return source.geometry, "band", field, tuple(source.bands), source.transfer
    raise ValueError(f"Missing measured definition for {field!r}.")


def _registered_child(parent: Camera, footprint: np.ndarray, detail: Observation) -> Camera:
    """Check depth, orientation, centre and local edges against a co-oriented subview."""
    child = Camera.from_dict(detail.camera)
    expected = parent.subview(footprint, resolution=child.resolution)
    if (
        child.projection != "orthographic"
        or child.depth != parent.depth
        or not np.allclose(child.center, expected.center, atol=1e-13, rtol=1e-14)
        or not np.allclose(child.horizontal, expected.horizontal, atol=1e-13, rtol=0)
        or not np.allclose(child.vertical, expected.vertical, atol=1e-13, rtol=0)
        or not np.allclose(child.to_dict()["width"], expected.to_dict()["width"], rtol=1e-12, atol=0)
    ):
        raise ValueError("The detail camera must match the requested orthographic footprint and depth.")
    return child


@dataclass(frozen=True, eq=False)
class Panel(ImagePanel):
    """One measured panel with optional camera registration and an observation definition.

    Attributes
    ----------
    ax : Axes
        Matplotlib axes holding this layer.
    artist : Artist
        Matplotlib artist for the displayed data.
    image : ImageData | RGBImage
        Registered pixels, with any requested unit conversion.
    field : str
        Name of the measured layer.
    _images : Mapping[str, ImageData | RGBImage]
        Source image mapping available for overlays.
    indicator : Artist, optional
        Optional inset marker.
    camera : Camera | None, optional
        Camera registration if known.
    _definition : tuple[Any, ...] | None, optional
        Optional observation definition for checking layer compatibility.

    See Also
    --------
    panels : Create panels from measured images.

    Notes
    -----
    Overlay markers in the same frame as the source. A physical scale bar requires
    calibrated axes and compatible camera geometry. An inset reusing pixels cannot
    recover subpixel structure.

    Examples
    --------
    Use a named map on a 3 by 2 detector.

    >>> from pynbodyext import viz
    >>> import numpy as np
    >>> p = viz.panels({"m": viz.image(np.arange(6).reshape(2, 3))})["m"]
    >>> assert p.image.data[1, 2] == 5
    """

    camera: Camera | None = None
    _definition: tuple[Any, ...] | None = None

    def _orthographic(self) -> None:
        if self.camera is not None and self.camera.projection != "orthographic":
            raise ValueError("This layer requires an orthographic detector.")

    def _physical(self) -> None:
        self._orthographic()
        super()._physical()

    def inset(
        self,
        roi: Region,
        *,
        bounds: Region | None = None,
        ax: Any = None,
        indicator: bool = False,
        detail: Observation | None = None,
    ) -> Self:
        """Display existing pixels or a separately measured orthographic subview.

        The ROI is (xmin, xmax, ymin, ymax) in displayed data coordinates.
        Choose bounds in axes fractions or supply independent axes. A detail
        must come from the same source and frame. Its recorded camera and
        selected output are checked, but a detached image cannot prove source
        identity. The returned panel uses the child camera's local coordinates.
        """
        if detail is None:
            return super().inset(roi, bounds=bounds, ax=ax, indicator=indicator)
        from pynbodyext.calculate import Observation

        if (
            not isinstance(detail, Observation)
            or not isinstance(self.image, ImageData)
            or self.camera is None
            or self._definition is None
        ):
            raise ValueError("Use measured parent and detail observations with recorded cameras.")
        if definition(detail, self.field) != self._definition:
            raise ValueError("The selected detail definition must match the parent observation.")
        self._physical()
        roi = detector_region(self.image, roi)
        scale = factor(self.image.x_units, "kpc", self.image.conversion_context)
        child = _registered_child(self.camera, np.asarray(roi) * scale, detail)
        images = detector_images(detail)
        image = images[self.field]
        x, y = child.edges
        check_edges(image, (x, y), (x.units, y.units))
        display = convert(image, self.image.units, self.image.conversion_context)
        assert display.extent is not None
        panel = self._inset(roi, bounds, ax, indicator, display, display.extent)
        return replace(panel, camera=child, _images=images)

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
        xy *= factor("kpc", self.image.x_units, self.image.conversion_context)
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
        """Scatter world positions inside the slab and detector.

        Bare xyz positions are kpc.
        """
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
        """Draw one circle per visible halo centre.

        Bare xyz positions and radii are kpc.
        """
        xy, keep = self._project(positions)
        radius = lengths_in_kpc(radii)
        if radius.shape != keep.shape or (radius <= 0).any():
            raise ValueError("Supply one positive halo radius per position.")
        r = radius[keep] * factor("kpc", self.image.x_units, self.image.conversion_context)
        return [self.aperture(size, center=pos, **kwargs) for pos, size in zip(xy, r, strict=True)]

    def _components(
        self, u: str | ImageData, v: str | ImageData, w: str | ImageData | None
    ) -> tuple[np.ndarray, np.ndarray]:
        self._orthographic()
        first, b = self._component_pair(u, v)
        if w is None:
            return first.data, b
        if self.camera is None:
            raise ValueError("Three Cartesian components require a camera.")
        xyz = np.stack((first.data, b, converted_pixels(self._image(w), first.units, first.conversion_context)), axis=-1)
        return xyz @ self.camera.horizontal, xyz @ self.camera.vertical
