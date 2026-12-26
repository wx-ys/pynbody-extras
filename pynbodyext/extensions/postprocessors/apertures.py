"""Circular measurements of intrinsic X-ray and SZ projections."""

import math
from collections.abc import Mapping
from typing import Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.calculate.nodes.base import CalculatorBase  # noqa: F401 - inherited source annotation
from pynbodyext.calculate.nodes.postprocessors import PostprocessorBase
from pynbodyext.calculate.params.fields import Param  # noqa: F401 - inherited source annotation
from pynbodyext.util.arrays import increasing_edges as _boundaries, scalar_in_units as _scalar

__all__ = ["GasAperture", "gas_aperture"]


def _clip(x: np.ndarray, y: np.ndarray, area: np.ndarray, radius: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Areas and centroids of rectangles intersected by an origin-centred disk."""
    dx, dy = np.diff(x), np.diff(y)
    xx, yy = np.meshgrid(x[:-1] + dx / 2, y[:-1] + dy / 2, indexing="ij")
    far = np.hypot(np.maximum(abs(x[:-1]), abs(x[1:]))[:, None], np.maximum(abs(y[:-1]), abs(y[1:])))
    near = np.hypot(np.maximum(0, np.maximum(x[:-1], -x[1:]))[:, None], np.maximum(0, np.maximum(y[:-1], -y[1:])))
    covered = np.where(far <= radius, area, 0.0)
    i, j = np.nonzero((far > radius) & (near < radius))
    if not i.size:
        return covered, xx, yy

    # Only boundary pixels need quadrature. Split at every horizontal edge
    # crossing. x=R sin(theta) removes the endpoint singularity of sqrt(R²-x²).
    # Each remaining integrand is a low-order trigonometric polynomial.
    left = np.maximum(-radius, x[i])
    right = np.minimum(radius, x[i + 1])
    heights = np.minimum(radius, np.abs([y[j], y[j + 1]]))
    cuts = np.sqrt((radius - heights) * (radius + heights))
    breaks = np.vstack((left, np.clip(np.vstack((-cuts, cuts)), left, right), right))
    angles = np.arcsin(np.sort(breaks, axis=0) / radius)
    nodes, weights = np.polynomial.legendre.leggauss(16)
    total, mx, my = np.zeros((3, len(i)))
    for a, b in zip(angles[:-1], angles[1:], strict=True):
        half = (b - a) / 2
        theta = (a + half)[:, None] + half[:, None] * nodes
        top = radius * np.cos(theta)
        lower = np.maximum(-top, y[j, None])
        upper = np.minimum(top, y[j + 1, None])
        strip = weights * half[:, None] * top * np.maximum(0, upper - lower)
        total += strip.sum(axis=1)
        mx += (strip * (radius * np.sin(theta))).sum(axis=1)
        my += (strip * (lower + upper) / 2).sum(axis=1)
    valid = total > 0
    xx[i[valid], j[valid]] = mx[valid] / total[valid]
    yy[i[valid], j[valid]] = my[valid] / total[valid]
    covered[i, j] = np.minimum(total, area[i, j])
    return covered, xx, yy


def _geometry(result: Mapping[str, Any], origin: np.ndarray, radius: float, mask: Any) -> tuple[np.ndarray, ...]:
    """Validate a detached physical grid before measuring any of its signals."""
    x, y = (_boundaries(result[name].in_units("kpc"), name) for name in ("x_edges", "y_edges"))
    area = np.asarray(result["pixel_area"].in_units("kpc^2"), dtype=float)
    geometry = np.outer(np.diff(x), np.diff(y))
    if (
        not area.size
        or area.shape != geometry.shape
        or not np.all(np.isfinite(area) & (area > 0))
        or not np.allclose(area, geometry, rtol=1e-12, atol=0)
    ):
        raise ValueError("pixel_area must match the projection edges.")
    covered, xx, yy = _clip(x - origin[0], y - origin[1], area, radius)
    if mask is not None:
        if np.ma.is_masked(mask):
            raise ValueError("A mask cannot contain missing entries.")
        mask = np.asarray(mask)
        if mask.dtype.kind != "b" or mask.shape != area.shape:
            raise ValueError("mask must be boolean and match the projection shape.")
        covered[~mask] = 0
    return x, y, area, covered, xx, yy


def _origin(center: Any) -> np.ndarray:
    if np.shape(center) != (2,) or np.ma.is_masked(center):
        raise ValueError("center must contain two coordinates.")
    if units.has_unit(center):
        center = center.in_units("kpc")
    return np.array([_scalar(c, "kpc", "center") for c in center])


def gas_aperture(
    result: Mapping[str, Any], radius: Any, *, center: Any = (0.0, 0.0), r500: Any = None, mask: Any = None
) -> dict[str, Any]:
    """Integrate one circular aperture on a live or detached GasProjection.

    Parameters
    ----------
    result : mapping
        GasProjection maps with physical pixel areas and x/y edges.
    radius : length
        Positive aperture radius, bare in kpc.
    center : pair, default (0, 0)
        Aperture centre in physical map coordinates, bare in kpc.
    r500 : length, optional
        Scale for dimensionless offsets, bare in kpc.
    mask : array of bool, optional
        True for observed pixels in bin order (nx, ny).

    Returns
    -------
    dict
        Covered area (kpc²), coverage and per-signal integral, peak and centroid
        diagnostics.

    See Also
    --------
    GasAperture : Bind the same measurement to a gas projection plan.

    Notes
    -----
    Numeric radii and the two center coordinates use kpc in projection axis
    order. A boolean mask in (nx, ny) order selects observed pixels. Assume
    uniform signal within each pixel. covered_area is the observed intersection
    in kpc² and coverage its fraction of the requested disk. No extrapolation.

    Each available signal has an integral, peak and centroid, their offsets
    from center in kpc and, if requested, offsets divided by r500.
    X-ray luminosities are apportioned by covered fraction (erg/s). Thermal
    Compton y and signed kinetic delta T/T are integrated over area (kpc²).
    The peak is the centre of the brightest intersected pixel in surface
    brightness, even when its centre is outside the disk. Ties use bin order.
    Centroids use the first moments of clipped pixels. Kinetic locations use
    absolute signal. A zero map has undefined positions. With no coverage
    the integral is also NaN.

    Examples
    --------
    Use gas at x = 0.5 and 1.5 kpc, y = 0.5 kpc, with opposite z velocities of -10
    and 10 km/s. The xy bin plan sky has edges [0, 1, 2] and [0, 1] kpc.

    >>> import numpy as np
    >>> from pynbodyext.properties import gas_aperture, GasProjection
    >>> maps = GasProjection(sky)(gas)
    >>> data = gas_aperture(maps, 2, center=(1, 0.5))
    >>> np.testing.assert_allclose(data["covered_area"], 2)
    """
    radius = _scalar(radius, "kpc", "radius")
    if r500 is not None:
        r500 = _scalar(r500, "kpc", "r500")
    if radius <= 0 or (r500 is not None and r500 <= 0):
        raise ValueError("radius and r500 must be positive.")
    origin = _origin(center)
    x, y, area, covered, xx, yy = _geometry(result, origin, radius, mask)
    valid = covered > 0
    total = math.fsum(covered[valid])
    data: dict[str, Any] = {
        "center": SimArray(origin, "kpc"),
        "radius": SimArray(radius, "kpc"),
        "covered_area": SimArray(total, "kpc^2"),
        "coverage": min(1.0, total / (np.pi * radius**2)),
    }
    if r500 is not None:
        data["r500"] = SimArray(r500, "kpc")

    def measure(field: str) -> dict[str, Any]:
        xray = field == "xray_luminosity"
        unit = "erg s^-1" if xray else "1"
        raw = np.asarray(result[field].in_units(unit), dtype=float)
        if raw.shape != area.shape:
            raise ValueError(f"{field} must match pixel_area.")
        values = raw[valid]
        if not np.isfinite(values).all() or (field != "ksz_delta_t_over_t" and np.any(values < 0)):
            raise ValueError(f"Invalid {field} in observed pixels.")
        if xray:
            signal = values * (covered[valid] / area[valid])
            brightness = values / area[valid]
        else:
            signal = values * covered[valid]
            brightness = abs(values)
        weights = abs(signal)
        norm = math.fsum(weights)
        peak = centroid = np.full(2, np.nan)
        if norm:
            i, j = (idx[np.argmax(brightness)] for idx in np.nonzero(valid))
            peak = np.array([x[i] + (x[i + 1] - x[i]) / 2, y[j] + (y[j + 1] - y[j]) / 2]) - origin
            centroid = np.array([math.fsum(weights * axis[valid]) / norm for axis in (xx, yy)])
        integral = math.fsum(signal) if total else np.nan
        output = {"integral": SimArray(integral, "erg s^-1" if xray else "kpc^2")}
        for name, point in (("peak", peak), ("centroid", centroid)):
            offset = np.hypot(*point)
            output[name] = SimArray(point + origin, "kpc")
            output[f"{name}_offset"] = SimArray(offset, "kpc")
            if r500 is not None:
                output[f"{name}_offset_r500"] = offset / r500
        return output

    signals = {"xray": "xray_luminosity", "thermal_sz": "compton_y", "kinetic_sz": "ksz_delta_t_over_t"}
    if not any(field in result for field in signals.values()):
        raise ValueError("Expected an X-ray or SZ projection.")
    for name, field in signals.items():
        if field in result:
            data[name] = measure(field)
    return data


@PostprocessorBase.dataclass
class GasAperture(PostprocessorBase[dict[str, Any]]):
    """Apply gas_aperture to a GasProjection source in a calculator graph.

    Parameters
    ----------
    radius : length
        Positive aperture radius, bare in kpc.
    center : pair, default (0, 0)
        Aperture centre in physical map coordinates, bare in kpc.
    r500 : length, optional
        Scale for dimensionless offsets, bare in kpc.
    source : calculator
        GasProjection plan providing binned gas signals.

    Returns
    -------
    dict
        .run(sim).value contains covered_area in kpc² and per-signal integrals and
        morphology.

    See Also
    --------
    gas_aperture : Evaluate an existing map with an optional mask.

    Notes
    -----
    Integrate over the available aperture area. A finite frame can truncate the
    aperture, so check the coverage before comparing signal totals.

    Examples
    --------
    Use gas at x = 0.5 and 1.5 kpc, y = 0.5 kpc, with opposite z velocities of -10
    and 10 km/s. The xy bin plan sky has edges [0, 1, 2] and [0, 1] kpc.

    >>> import numpy as np
    >>> from pynbodyext.properties import GasAperture, GasProjection
    >>> plan = GasAperture(2, center=(1, 0.5), source=GasProjection(sky))
    >>> np.testing.assert_allclose(plan(gas)["covered_area"], 2)
    """

    signature_name = "pynbodyext.properties.GasAperture"
    radius: Any
    center: Any = (0.0, 0.0)
    r500: Any = None

    def process(self, value: Mapping[str, Any]) -> dict[str, Any]:
        """Integrate projected X-ray or SZ signals and locate peaks and centroids within the aperture."""
        return gas_aperture(value, self.radius, center=self.center, r500=self.r500)
