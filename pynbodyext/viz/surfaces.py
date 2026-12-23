"""Find the first thresholded cell on each ordered camera ray and shade the resulting depth."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import partial
from typing import Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.calculate import VolumeData
from pynbodyext.imaging.image import ImageData
from pynbodyext.imaging.volume import Camera, JointScene, VoronoiVolume
from pynbodyext.imaging.volume.render import _check_batch_size, _detector_image, _entry_depths, _grid_trace, _Segments
from pynbodyext.util.arrays import scalar_in_units
from pynbodyext.util.rays import _prepare

from .effects import surface_rgb
from .leaves import LeafVolume
from .scenes import scene


@dataclass(frozen=True, eq=False)
class Surface:
    """Near-to-entry distances in kpc and optional scalar values from the same cells."""

    camera: Camera
    field: str
    threshold: SimArray
    depth: ImageData
    values: ImageData | None

    def rgb(
        self,
        *,
        cmap: str = "viridis",
        scale: str = "linear",
        limits: tuple[float, float] | None = None,
        **lighting: Any,
    ) -> np.ndarray:
        """Shade an orthographic surface. Forward lighting and backend options to surface_rgb.

        With color_by, map finite samples through the selected palette, using
        the first and 99th percentiles unless given fixed limits. Missing colours
        and missed rays are black. Without color_by, supply color= for a solid RGB.
        """
        if self.camera.projection != "orthographic":
            raise ValueError("Depth shading requires an orthographic camera with physical detector axes.")
        if self.values is not None:
            from pynbodyext.plot.image import get_cmap

            from .colors import _norm, color_limits

            if "color" in lighting:
                raise ValueError("Choose either a solid color or a color_by field.")
            data = self.values.data
            valid = np.isfinite(data)
            if scale == "log":
                valid &= data > 0
            if limits is None:
                if valid.any():
                    limits = color_limits(self.values, scale=scale)
                else:
                    limits = (1.0, 2.0) if scale == "log" else (-1.0, 1.0)
            norm = _norm(scale, limits)
            color = np.zeros((*data.shape, 3))
            color[valid] = get_cmap(cmap)(norm(data[valid]))[:, :3]
            lighting["color"] = color
        return surface_rgb(self.depth, **lighting)


def _traversal(
    source: Any, camera: Camera, names: tuple[str, ...]
) -> tuple[Mapping[str, SimArray], Callable[[int, int], _Segments], Mapping[str, Any] | None]:
    """Reuse the measured scene's geometry and clipping rules for ordered batches."""
    volume = scene(source)._backend
    if isinstance(volume, JointScene):
        volume = volume.gas
    if isinstance(volume, LeafVolume):
        columns = {name: volume.column(name) for name in names}
        bounds = None if volume.tree["periodic"] else {"axes": tuple("xyz"), "edges": volume._edges}
        return columns, partial(volume._segments, camera), bounds
    if isinstance(volume, VoronoiVolume):
        if any(name in volume._gradients for name in names):
            raise ValueError("Threshold surfaces require piecewise constant columns without reconstructed gradients.")

        def trace(first: int, stop: int) -> _Segments:
            return volume._trace(*camera.rays(first, stop))

        return volume._fields, trace, None
    if isinstance(volume, VolumeData):
        grid = _prepare(volume, names[0], names[1:])
        return grid, _grid_trace(grid, camera), None if grid["periodic"] else grid
    raise TypeError("Supply a measured Cartesian, Voronoi or adaptive leaf volume.")


def _first_hit(
    values: np.ndarray, threshold: float, lengths: np.ndarray, offsets: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return local rays, their first qualifying segments and the distance through preceding cells."""
    active = np.flatnonzero(np.diff(offsets))
    accepted = np.isfinite(values) & (values >= threshold)
    indices = np.where(accepted, np.arange(len(values)), len(values))
    first = np.minimum.reduceat(indices, offsets[active])
    found = first < len(values)
    rays, selected = active[found], first[found]
    starts = offsets[rays]
    # Sum separately on each ray. Subtracting two global prefix sums can
    # erase a short foreground segment after a long sequence of other rays.
    prefix = np.add.reduceat(lengths, np.column_stack((starts, selected)).ravel())[::2]
    return rays, selected, np.where(starts == selected, 0.0, prefix)


def first_surface(
    source: Any,
    camera: Camera,
    *,
    field: str = "rho",
    threshold: Any,
    color_by: str | None = None,
    batch_size: int = 4096,
) -> Surface:
    """Locate the entrance to the first finite cell with field >= threshold.

    Supply a bare threshold in field units or a compatible physical quantity.
    Depth starts at the camera near plane, including any empty foreground.
    The first sample can already qualify at depth zero. A ray with no match
    has NaN depth. A missing colour value leaves the measured depth intact.
    """
    if not isinstance(camera, Camera):
        raise TypeError("Supply a Camera.")
    _check_batch_size(batch_size)
    names = (field,) if color_by is None or color_by == field else (field, color_by)
    if any(not isinstance(name, str) or not name.strip() for name in names):
        raise ValueError("Supply nonempty field names.")
    columns, trace, bounds = _traversal(source, camera, names)
    unit = columns[field].units
    try:
        limit = scalar_in_units(threshold, unit, "threshold")
    except (units.UnitsException, KeyError, ArithmeticError, ValueError) as exc:
        raise ValueError("Supply a finite scalar threshold convertible to the field units.") from exc
    nx, ny = camera.resolution
    depth = np.full(nx * ny, np.nan)
    values = np.full_like(depth, np.nan) if color_by is not None else None
    src = np.asarray(columns[field])
    color = np.asarray(columns[color_by]) if color_by is not None else None
    for first in range(0, depth.size, int(batch_size)):
        stop = min(depth.size, first + int(batch_size))
        indices, lengths, offsets, _ = trace(first, stop)
        rays, selected, prefix = _first_hit(src[indices].astype(float, copy=False), limit, lengths, offsets)
        if bounds is not None and rays.size:
            prefix += _entry_depths(bounds, camera, first, stop)[rays]
        depth[first + rays] = prefix
        if color is not None and values is not None:
            samples = color[tuple(index[selected] for index in indices)]
            values[first + rays] = np.where(np.isfinite(samples), samples, np.nan)
    if camera.projection == "fisheye":
        depth[~camera.valid_pixels.ravel()] = np.nan
    image = None
    if values is not None and color_by is not None:
        values[~np.isfinite(depth)] = np.nan
        image = _detector_image(camera, values.reshape(nx, ny).T, color_by, columns[color_by].units)
    distance = _detector_image(camera, depth.reshape(nx, ny).T, "surface_depth", units.kpc)
    return Surface(camera, field, SimArray(limit, unit), distance, image)
