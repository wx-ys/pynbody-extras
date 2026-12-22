"""Scalar transforms of detached Cartesian measurements in physical coordinates."""

from __future__ import annotations

from operator import index as integer_index
from typing import TYPE_CHECKING, Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.util.arrays import scalar_in_units
from pynbodyext.util.rays import _prepare

from .images import image_type

if TYPE_CHECKING:
    from collections.abc import Callable

    from pynbodyext.plot.image import ImageData

    from .volumes import VolumeData

# Folding a periodic filter first materializes the offsets and their weights.
# Limit each temporary vector to about 16 MiB, irrespective of the box size.
_MAX_PERIODIC_RADIUS = 1 << 20


def _volume_kernel(name: str) -> Callable[..., Any] | None:
    """Keep older wheels and installations without the optional extension usable."""
    try:
        from pynbodyext import _native
    except ImportError:
        return None
    return getattr(_native, name, None)


def _dimension(axes: tuple[str, ...], axis: str) -> int:
    if not isinstance(axis, str) or axis not in axes:
        raise ValueError("Select a Cartesian axis by name (x, y or z).")
    return axes.index(axis)


def _slice_index(index: int) -> int:
    if isinstance(index, (bool, np.bool_)) or np.ma.isMaskedArray(index):
        raise TypeError("Supply an unmasked integer bin index.")
    return integer_index(index)


def _sigma_kpc(sigma: Any) -> float:
    if np.ma.isMaskedArray(sigma):
        raise ValueError("Gaussian sigma cannot be masked.")
    width = scalar_in_units(sigma, "kpc", "Gaussian sigma")
    if width < 0:
        raise ValueError("Gaussian sigma must be nonnegative.")
    return width


def _floating(column: SimArray) -> np.ndarray:
    """Borrow float32/64 fields and promote integer counts for both kernels."""
    data = np.asarray(column)
    return data if data.dtype in (np.float32, np.float64) else data.astype(float)


def slice_volume(volume: VolumeData, axis: str, index: int, field: str = "values") -> ImageData:
    """Select one bin along axis, keeping the remaining axes in their declared order."""
    source = _prepare(volume, field, ())
    dim = _dimension(source["axes"], axis)
    index = _slice_index(index)
    n = len(source["edges"][dim]) - 1
    if not -n <= index < n:
        raise IndexError(f"Bin index {index} is out of range for axis {axis!r}.")
    x, y = [i for i in range(3) if i != dim]
    plane = np.moveaxis(np.asarray(source[field]), dim, 0)[index]
    return image_type()(
        data=plane.T.copy(),
        units=source[field].units,
        label=field,
        x_edges=source["edges"][x],
        y_edges=source["edges"][y],
        x_units=units.kpc,
        y_units=units.kpc,
        x_label=source["axes"][x],
        y_label=source["axes"][y],
    )


def _gaussian(edges: np.ndarray, sigma: float, periodic: bool) -> np.ndarray:
    """Build one normalized filter. Fold repeated wraps onto a single period."""
    widths = np.diff(edges)
    n = len(widths)
    if not sigma or n == 1:
        return np.ones(1)
    if not np.allclose(widths, widths[0], rtol=1e-9, atol=0):
        raise ValueError("Gaussian smoothing requires uniform spacing along each grid axis.")
    pixels = sigma / float(widths[0])
    if periodic and 4 * pixels + 0.5 >= _MAX_PERIODIC_RADIUS + 1:
        raise ValueError(f"Gaussian radius on a periodic axis cannot exceed {_MAX_PERIODIC_RADIUS} cells.")
    radius = int(4 * pixels + 0.5) if periodic else int(min(4 * pixels + 0.5, n - 1))
    if radius == 0:
        return np.ones(1)
    offsets = np.arange(-radius, radius + 1)
    weights = np.exp(-0.5 * np.square(offsets / pixels))
    if radius >= n:
        # On an even grid the two end points are the same periodic cell.
        folded = np.bincount(offsets % n, weights)
        weights = folded[np.arange(-(n // 2), n // 2 + 1) % n]
        if n % 2 == 0:
            weights[[0, -1]] *= 0.5
    return weights / weights.sum()


def _smooth_reference(data: np.ndarray, kernels: tuple[np.ndarray, ...], periodic: bool) -> np.ndarray:
    from scipy.ndimage import correlate1d

    valid = np.isfinite(data)
    out = np.where(valid, data, 0.0).astype(float, copy=False)
    support = valid.astype(float)
    for axis, weights in enumerate(kernels):
        mode = "wrap" if periodic else "constant"
        correlate1d(out, weights, axis=axis, output=out, mode=mode)
        correlate1d(support, weights, axis=axis, output=support, mode=mode)
    np.divide(out, support, where=valid, out=out)
    out[~valid] = np.nan
    return out


def smooth_volume(volume: VolumeData, sigma: Any, field: str = "values") -> VolumeData:
    """Smooth one field with an isotropic physical Gaussian and retain missing cells."""
    width = _sigma_kpc(sigma)
    source = _prepare(volume, field, ())
    periodic = source["periodic"]
    kernels = tuple(_gaussian(edges, width, periodic) for edges in source["edges"])
    data = _floating(source[field])
    native = _volume_kernel("volume_smooth")
    out = native(data, kernels, periodic) if native else None
    if out is None:
        out = _smooth_reference(data, kernels, periodic)
    result = type(volume)(volume)
    result[field] = SimArray(out, source[field].units, copy=False)
    return result


def _gradient_reference(data: np.ndarray, dim: int, widths: np.ndarray, periodic: bool) -> np.ndarray:
    # Combine the two secant slopes using the distance to the opposite centre.
    values = np.moveaxis(np.where(np.isfinite(data), data, np.nan).astype(float, copy=False), dim, 0)
    if periodic:
        values = np.concatenate((values[-1:], values, values[:1]))
        widths = np.pad(widths, 1, mode="wrap")
    steps = (0.5 * widths[:-1] + 0.5 * widths[1:])[:, None, None]
    slopes = np.diff(values, axis=0) / steps
    left, right = steps[:-1], steps[1:]
    out = slopes[:-1] / (1 + left / right) + slopes[1:] / (1 + right / left)
    if not periodic:
        out = np.concatenate((slopes[:1], out, slopes[-1:]))
    return np.moveaxis(out, 0, dim)


def gradient_volume(volume: VolumeData, axis: str, field: str = "values") -> VolumeData:
    """Differentiate at physical cell centres, using one-sided slopes at finite edges."""
    source = _prepare(volume, field, ())
    dim = _dimension(source["axes"], axis)
    widths = np.diff(source["edges"][dim])
    if len(widths) < 2:
        raise ValueError("A derivative requires at least two cells along the selected axis.")
    if not np.isfinite(widths).all() or np.min(widths) <= 1 / float(np.finfo(float).max):
        raise ValueError("Cell spacing is outside the supported range for derivative coefficients.")
    periodic = source["periodic"]
    data = _floating(source[field])
    native = _volume_kernel("volume_gradient")
    out = native(data, dim, widths, periodic) if native else None
    if out is None:
        out = _gradient_reference(data, dim, widths, periodic)
    result = type(volume)(volume)
    result[field] = SimArray(out, source[field].units / units.kpc, copy=False)
    return result
