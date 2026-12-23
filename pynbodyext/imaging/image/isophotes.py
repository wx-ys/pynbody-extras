"""Geometry of a finite-pixel brightness selection."""

from typing import Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.util.arrays import scalar_in_units


def isophote_shape(
    data: Any, threshold: Any, *, upper: Any = None, x_edges: Any = None, y_edges: Any = None
) -> dict[str, Any]:
    """Area and unweighted geometric shape of a surface-brightness selection.

    Pass a 2-D image in (row y, column x) order. Include every finite pixel
    at or above threshold, or in [threshold, upper) for a brightness band.
    Edges default to unit pixels starting at zero. Supply both axes in common
    coordinates or as compatible SimArrays. First and second moments integrate
    each rectangle, including its finite width. Ellipticity is 1-b/a from
    principal RMS lengths. Position angles run from +x towards +y modulo
    180 degrees and are undefined for round or empty selections.
    """
    target = data.units if units.has_unit(data) else "1"
    lo = scalar_in_units(threshold, target, "threshold")
    hi = np.inf if upper is None else scalar_in_units(upper, target, "upper")
    pixels = np.asarray(data)
    if pixels.ndim != 2 or pixels.dtype.kind not in "iuf" or hi <= lo:
        raise ValueError("Use real 2-D data and upper > threshold.")
    if bool(units.has_unit(x_edges)) != bool(units.has_unit(y_edges)):
        raise ValueError("Supply units for both spatial axes or neither.")
    length = x_edges.units if units.has_unit(x_edges) else units.Unit("1")

    def edges(values: Any, n: int) -> np.ndarray:
        if values is None:
            return np.arange(n + 1, dtype=float)
        if units.has_unit(values):
            values = values.in_units(length)
        result = np.asarray(values, dtype=float)
        if result.ndim != 1 or not np.isfinite(result).all() or np.any(np.diff(result) <= 0):
            raise ValueError("edges must be a strictly increasing finite vector.")
        if len(result) != n + 1:
            raise ValueError("Edges must match the image dimensions.")
        return result

    x, y = edges(x_edges, pixels.shape[1]), edges(y_edges, pixels.shape[0])
    row, col = np.nonzero((pixels >= lo) & (pixels < hi) & ~np.ma.getmaskarray(data))
    dx, dy = np.diff(x)[col], np.diff(y)[row]
    weight = dx * dy
    area = weight.sum()
    point = np.full(2, np.nan)
    ratio = pa = np.nan
    if area:
        xy = np.column_stack((x[col] + dx / 2, y[row] + dy / 2))
        point = np.average(xy, axis=0, weights=weight)
        xy -= point
        cov = xy.T @ (weight[:, None] * xy)
        cov += np.diag([weight @ (dx * dx), weight @ (dy * dy)]) / 12
        minor, major = np.linalg.eigvalsh(cov)
        ratio = np.sqrt(max(0.0, minor) / major)
        if major - minor > 1e-12 * major:
            pa = float(0.5 * np.degrees(np.arctan2(2 * cov[0, 1], cov[0, 0] - cov[1, 1]))) % 180
            if pa == 180:
                pa = 0.0
    return {
        "area": SimArray(area, length**2),
        "centroid": SimArray(point, length),
        "axis_ratio": ratio,
        "ellipticity": 1 - ratio,
        "pa_deg": pa,
    }
