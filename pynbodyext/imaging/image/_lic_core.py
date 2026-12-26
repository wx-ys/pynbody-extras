"""Shared detector alignment, streamline sampling and direct LIC convolution."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from pynbodyext.imaging.registration import check_edges, converted_pixels, factor
from pynbodyext.util import deps

from ._arrays import aligned_mask, validity_mask
from .data import ImageData, as_image

if TYPE_CHECKING:
    from ._types import MapLike, MaskLike


def _prepare(
    horizontal: MapLike, vertical: MapLike, mask: MaskLike = None, *, keep_zero: bool = False
) -> tuple[ImageData, ImageData, np.ndarray]:
    """Register components and convert to signed pixel rates in the first map's units."""
    first, second = as_image(horizontal), as_image(vertical)
    if first.shape != second.shape or min(first.shape) == 0:
        raise ValueError("LIC requires two nonempty images of the same shape.")
    if not first.uniform or not second.uniform:
        raise ValueError("LIC requires a uniform Cartesian detector.")
    context = first.conversion_context
    edges, axes = (first.x_edges, first.y_edges), (first.x_units, first.y_units)
    check_edges(second, edges, axes, context)
    if mask is not None and (isinstance(mask, ImageData) or getattr(mask, "bins", None) is not None):
        check_edges(as_image(mask), edges, axes, context)
    if np.iscomplexobj(first.data) or np.iscomplexobj(second.data):
        raise ValueError("LIC requires real vector components.")
    dx = 1.0 if first.x_edges is None else first.x_edges[1] - first.x_edges[0]
    dy = 1.0 if first.y_edges is None else first.y_edges[1] - first.y_edges[0]
    dy *= factor(first.y_units, first.x_units, context)
    field = np.empty(first.shape, dtype=complex)
    field.real = np.asarray(first.data, dtype=float) / dx
    field.imag = converted_pixels(second, first.units, context) / dy
    valid = validity_mask(field, aligned_mask(mask))
    if not keep_zero:
        valid &= field != 0
    field[~valid] = np.nan
    return first, second, field


def _sample(field: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Bilinear samples at x + iy, with NaN outside the pixel centres or across a gap."""
    ny, nx = field.shape
    x, y = points.real, points.imag
    inside = (x >= 0) & (x <= nx - 1) & (y >= 0) & (y <= ny - 1)
    x, y = np.where(inside, x, 0), np.where(inside, y, 0)
    i, j = x.astype(np.intp), y.astype(np.intp)
    # At an exact centre do not read a zero-weight neighbour that could be NaN.
    k, m = np.ceil(x).astype(np.intp), np.ceil(y).astype(np.intp)
    fx, fy = x - i, y - j
    low = field[j, i] * (1 - fx) + field[j, k] * fx
    high = field[m, i] * (1 - fx) + field[m, k] * fx
    return np.where(inside, low * (1 - fy) + high * fy, np.nan)


def _direction(vector: np.ndarray) -> np.ndarray:
    """Use pixel arc length, ending the trace at a stagnation point."""
    with np.errstate(over="ignore"):
        length = np.abs(vector)
    # Avoid an infinite magnitude or reciprocal for finite components.
    extreme = (length > 0) & ((length < np.finfo(float).tiny) | np.isinf(length)) & np.isfinite(vector)
    if np.any(extreme):
        values = vector[extreme]
        scale = np.maximum(np.abs(values.real), np.abs(values.imag))
        vector = vector.copy()
        vector[extreme] = values.real / scale + 1j * (values.imag / scale)
        length[extreme] = np.abs(vector[extreme])
    return np.divide(vector, length, out=np.full_like(vector, np.nan), where=np.isfinite(length) & (length > 0))


def _trace(field: np.ndarray, noise: np.ndarray, steps: int, step: float, kernel: str, paths: Any = None) -> np.ndarray:
    """Follow both directions by midpoint integration, in bounded batches of seeds."""
    weights = np.ones(steps) if kernel == "box" else np.hanning(2 * steps + 3)[steps + 2 : -1]
    if paths is not None:
        return paths.trace(noise, weights, False)
    native = deps._native_symbol("lic_trace")
    if native is not None:
        return native(field, noise, weights, step, False)
    seeds = np.flatnonzero(np.isfinite(field))
    output = np.full(field.shape, np.nan)
    for start in range(0, len(seeds), 32768):
        ids = seeds[start : start + 32768]
        y, x = np.divmod(ids, field.shape[1])
        origin = x + 1j * y
        initial = _direction(field[y, x])
        total = noise[y, x]
        count = np.ones(len(ids))
        for signed_step in (-step, step):
            pos, tangent = origin, initial
            for weight in weights:
                mid = pos + (0.5 * signed_step) * tangent
                pos = pos + signed_step * _direction(_sample(field, mid))
                tangent = _direction(_sample(field, pos))
                alive = np.isfinite(tangent)
                if not alive.any():
                    break
                total += weight * np.where(alive, _sample(noise, pos), 0)
                count += weight * alive
        output[y, x] = total / count
    return output
