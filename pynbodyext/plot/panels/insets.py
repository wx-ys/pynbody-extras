"""Place detail axes and mark a parent footprint independently of the detail's local origin."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from pynbody import units

from pynbodyext.imaging.registration import factor

from .geometry import check_image_axes, check_independent

if TYPE_CHECKING:
    from pynbodyext.imaging.image import ImageData, RGBImage

Region = tuple[float, float, float, float]


def detector_region(image: ImageData | RGBImage, roi: Region) -> Region:
    """Express a rectangle in the detector's native horizontal and vertical units."""
    values = np.asarray(roi)
    if values.shape != (4,) or values.dtype.kind not in "iuf" or np.ma.is_masked(roi):
        raise ValueError("Supply four finite detector coordinates.")
    if units.has_unit(roi):
        src = getattr(roi, "units", None)
        dx = factor(src, image.x_units, image.conversion_context)
        dy = factor(src, image.y_units, image.conversion_context)
        values = values * (dx, dx, dy, dy)
    x0, x1, y0, y1 = map(float, values)
    if not np.isfinite(values).all() or x0 >= x1 or y0 >= y1:
        raise ValueError("Supply increasing finite x and y limits.")
    return x0, x1, y0, y1


def rectangle(roi: Region) -> Region:
    """Convert detector coordinates to Matplotlib rectangle bounds."""
    x0, x1, y0, y1 = roi
    return x0, y0, x1 - x0, y1 - y0


def inset_axes(parent: Any, image: ImageData | RGBImage, roi: Region, bounds: Region | None, ax: Any) -> Any:
    """Check the footprint and obtain independent axes for the detail."""
    left, right, bottom, top = image.extent or (0, image.shape[1], 0, image.shape[0])
    x0, x1, y0, y1 = roi
    if x0 < left or x1 > right or y0 < bottom or y1 > top:
        raise ValueError("The inset footprint must lie inside the measured image.")
    if (ax is None) == (bounds is None):
        raise ValueError("Supply inset bounds or existing axes.")
    if ax is not None:
        check_image_axes(ax)
        check_independent(ax)
        if ax is parent or ax.figure is not parent.figure:
            raise ValueError("Use independent inset axes in the same figure.")
        return ax
    return place_inset(parent, bounds)


def place_inset(parent: Any, bounds: Region | None) -> Any:
    """Create a detail or colour-bar axes in parent axes fractions."""
    placement = np.asarray(bounds)
    if (
        placement.shape != (4,)
        or np.ma.is_masked(bounds)
        or placement.dtype.kind not in "iuf"
        or not np.isfinite(placement).all()
        or np.any(placement[2:] <= 0)
    ):
        raise ValueError("Use finite axes fractions (left, bottom, width, height) with positive sizes.")
    return parent.inset_axes(placement)


def show_region(parent: Any, child: Any, roi: Region, local: Region, indicator: bool) -> Any:
    """Match the parent orientation and attach the indicator in its own coordinates."""
    x0, x1, y0, y1 = local
    child.set_xlim((x1, x0) if parent.xaxis_inverted() else (x0, x1))
    child.set_ylim((y1, y0) if parent.yaxis_inverted() else (y0, y1))
    if indicator:
        return parent.indicate_inset(rectangle(roi), inset_ax=child)
    return None
