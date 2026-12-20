"""Connected components over oriented image values, shared by direct and DAG APIs."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from pynbody import units

from pynbodyext.util.arrays import scalar_in_units

if TYPE_CHECKING:
    from pynbodyext.util._type import UnitLike

    from .data import ImageData


def segment(
    image: ImageData, threshold: float | UnitLike, *, connectivity: int, min_pixels: int, surface_brightness: bool
) -> dict[str, np.ndarray]:
    from scipy import ndimage

    if isinstance(min_pixels, (bool, np.bool_)) or not isinstance(min_pixels, (int, np.integer)) or min_pixels < 1:
        raise ValueError("min_pixels must be a positive integer.")
    if connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8.")
    if not isinstance(surface_brightness, bool):
        raise ValueError("surface_brightness must be a boolean.")
    if image.data.dtype.kind not in "iuf":
        raise ValueError("Image pixels must be real numbers.")
    target = "1" if image.units is None or isinstance(image.units, units.NoUnit) else image.units
    cut = scalar_in_units(threshold, target, "threshold", **image.conversion_context)
    mask = np.isfinite(image.data) & (image.data >= cut)
    raw, nlabels = ndimage.label(mask, structure=ndimage.generate_binary_structure(2, connectivity // 4))
    counts = np.bincount(raw.ravel(), minlength=nlabels + 1)
    keep = counts >= min_pixels
    keep[0] = False
    labels = np.where(keep, np.cumsum(keep), 0)[raw]
    count = counts[keep]
    gini, m20 = np.full(len(count), np.nan), np.full(len(count), np.nan)
    # Restrict each measurement to its bounding box while preserving the
    # original axis spacing and units on nonuniform grids.
    if len(count):
        for i, (rows, cols) in enumerate(ndimage.find_objects(labels)):
            if count[i] < 2:
                continue
            segment = labels[rows, cols] == i + 1
            pixels = image.data[rows, cols]
            flux = pixels[segment]
            if not np.any(flux):
                continue
            region = type(image)(
                pixels,
                x_edges=None if image.x_edges is None else image.x_edges[cols.start : cols.stop + 1],
                y_edges=None if image.y_edges is None else image.y_edges[rows.start : rows.stop + 1],
                x_units=image.x_units,
                y_units=image.y_units,
            )
            morphology = region.process.morphology
            gini[i] = morphology.gini(mask=segment, surface_brightness=surface_brightness)
            if np.all(flux >= 0) and np.count_nonzero(flux) >= 2:
                m20[i] = morphology.m20(mask=segment, surface_brightness=surface_brightness)
    return {"labels": labels, "count": count, "gini": gini, "m20": m20}
