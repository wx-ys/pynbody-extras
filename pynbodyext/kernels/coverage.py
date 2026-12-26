"""Threshold coverage in annuli and opposing sectors of a projected column."""

from collections.abc import Mapping
from typing import Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.util.arrays import increasing_edges as _boundaries, scalar_in_units as _scalar


def coverage_settings(
    threshold: Any, radial_edges: Any, pa_deg: float, half_angle_deg: float
) -> tuple[float, np.ndarray]:
    cut = _scalar(threshold, "cm^-2", "threshold")
    if units.has_units(radial_edges):
        radial_edges = radial_edges.in_units("kpc")
    if np.ndim(radial_edges) != 1:
        raise ValueError("radial_edges must be one-dimensional.")
    edges = _boundaries([_scalar(edge, "kpc", "radius") for edge in radial_edges], "radial_edges")
    if cut < 0 or len(edges) < 2 or edges[0] < 0:
        raise ValueError("Use a nonnegative threshold and at least two nonnegative radial_edges.")
    if not np.isfinite(pa_deg) or not 0 < half_angle_deg <= 90:
        raise ValueError("Use finite pa_deg and 0 < half_angle_deg <= 90.")
    return cut, edges


def covering_fraction(
    result: Mapping[str, Any],
    threshold: Any,
    radial_edges: Any,
    *,
    mask: np.ndarray | None = None,
    pa_deg: float = 0.0,
    half_angle_deg: float = 90.0,
) -> dict[str, SimArray]:
    """Measure the fraction of valid projected area at or above a column threshold.

    Numeric thresholds use cm^-2, radii kpc. Pixel centres assign whole
    pixels to half-open annuli about the origin. True entries in mask
    select observed pixels in bin order, including measured zeros. A
    finite half-angle below 90 selects opposing sectors around pa_deg,
    measured from the first axis towards the second. The central pixel
    at exactly zero radius has no azimuth and is omitted for sectors.
    Annuli with no valid area have undefined coverage.
    """
    cut, edges = coverage_settings(threshold, radial_edges, pa_deg, half_angle_deg)
    x, y = (np.asarray(result[key].in_units("kpc")) for key in ("x_edges", "y_edges"))
    dx = ((x[1:] + x[:-1]) / 2)[:, None]
    dy = (y[1:] + y[:-1]) / 2
    radius = np.hypot(dx, dy)
    column = np.asarray(result["column_density"].in_units("cm^-2"))
    area = np.asarray(result["pixel_area"].in_units("kpc^2"))
    if column.shape != radius.shape or area.shape != radius.shape or not np.all(np.isfinite(area) & (area > 0)):
        raise ValueError("Column geometry requires matching maps with positive finite pixel areas.")
    valid = np.isfinite(column)
    if mask is not None:
        if np.ma.is_masked(mask):
            raise ValueError("A mask cannot contain missing entries.")
        mask = np.asarray(mask)
        if mask.shape != column.shape or mask.dtype.kind != "b":
            raise ValueError("mask must be boolean with the same shape as the column map.")
        valid &= mask
    if half_angle_deg < 90:
        angle = np.degrees(np.arctan2(dy, dx))
        valid &= (radius > 0) & (np.abs((angle - pa_deg + 90) % 180 - 90) <= half_angle_deg)
    index = np.searchsorted(edges, radius, side="right") - 1
    valid &= (index >= 0) & (index < len(edges) - 1)

    def areas(keep: np.ndarray) -> np.ndarray:
        return np.bincount(index[keep], weights=area[keep], minlength=len(edges) - 1).astype(float, copy=False)

    total = areas(valid)
    covered = areas(valid & (column >= cut))
    fraction = np.divide(covered, total, out=np.full_like(total, np.nan), where=total > 0)
    return {
        "radial_edges": SimArray(edges, "kpc"),
        "threshold": SimArray(cut, "cm^-2"),
        "valid_area": SimArray(total, "kpc^2"),
        "covered_area": SimArray(covered, "kpc^2"),
        "covering_fraction": SimArray(fraction, "1"),
    }
