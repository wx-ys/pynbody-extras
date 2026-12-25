"""Bound the support lists for projected cubic-spline display samples."""

from collections.abc import Iterator
from typing import Any

import numpy as np
from pynbody.sph.kernels import CubicSplineKernel

from pynbodyext.calculate.bins._sph.geometry import SlabGrid
from pynbodyext.calculate.bins._sph.scatter import kernel_table, scatter_pairs
from pynbodyext.imaging.volume import Camera
from pynbodyext.kernels.grids import kernel_weights
from pynbodyext.util.arrays import lengths_in_kpc, scalar_in_units

from . import _gpu

_PAIR_BUDGET = 1 << 19
_TILE = 8


def _grid(camera: Camera, side: int) -> SlabGrid:
    """Create a row-major detector with one cell per pixel or GPU tile."""
    x, y = map(np.asarray, camera.edges)
    nx, ny = camera.resolution
    dx, dy = np.ptp(x) / nx, np.ptp(y) / ny
    columns, rows = (nx + side - 1) // side, (ny + side - 1) // side
    centers = (y[0] + (np.arange(rows) + 0.5) * dy * side, x[0] + (np.arange(columns) + 0.5) * dx * side)
    return SlabGrid((rows, columns), (1, 0), centers, (y[0], x[0]), (dy * side, dx * side), (columns, 1))


def _batches(grid: SlabGrid, radius: np.ndarray) -> Iterator[slice]:
    """Bound expanded pairs by the budget or a single detector, whichever is larger."""
    footprint = np.ones(len(radius), dtype=np.int64)
    for n, width in zip(grid.shape, grid.widths, strict=True):
        footprint *= np.minimum(np.ceil(2 * radius / width) + 2, n).astype(np.int64)
    end = np.cumsum(footprint)
    start = 0
    while start < len(radius):
        limit = _PAIR_BUDGET + (end[start - 1] if start else 0)
        stop = max(start + 1, int(np.searchsorted(end, limit, side="right")))
        yield slice(start, stop)
        start = stop


def project(camera: Camera, xyz: np.ndarray, mass: np.ndarray, smooth: Any, *, gpu: bool) -> np.ndarray:
    """Select by particle centre in depth and by projected kernel support on the detector."""
    if np.ndim(smooth) == 0:
        length = scalar_in_units(smooth, "kpc", "smooth")
        if length <= 0:
            raise ValueError("Smoothing length must be positive.")
        smoothing = np.broadcast_to(length, (len(xyz),))
    else:
        smoothing = lengths_in_kpc(smooth)
        if smoothing.shape != (len(xyz),) or np.any(smoothing <= 0):
            raise ValueError("Supply a positive smoothing length per particle.")

    kernel = CubicSplineKernel().projection()
    grid = _grid(camera, _TILE if gpu else 1)
    nx, ny = camera.resolution
    axes = np.stack((camera.horizontal, camera.vertical, camera.normal))
    result = np.zeros((ny, nx, 1))
    # Limit the work per shader invocation, even if every particle hits
    # the same pixel. GPU tiles only gather their own candidate list.
    block = 1 << 16
    for first in range(0, len(xyz), block):
        section = slice(first, first + block)
        local = (xyz[section] - camera.center) @ axes.T
        keep = (local[:, 2] >= -camera.depth / 2) & (local[:, 2] < camera.depth / 2) & (mass[section] > 0)
        _accumulate(grid, kernel, local[keep, :2], smoothing[section][keep], mass[section][keep, None], result, gpu=gpu)
    return result[..., 0]


def _accumulate(
    grid: SlabGrid, kernel: Any, xy: np.ndarray, h: np.ndarray, signal: np.ndarray, image: np.ndarray, *, gpu: bool
) -> None:
    """Share one support list and one kernel lookup across one or three channels."""
    ny, nx, channels = image.shape
    result = image.reshape(-1, channels)
    for batch in _batches(grid, 2 * h):
        # scatter_pairs numbers cells in row, column order.
        length = h[batch]
        cell, distance2, point = scatter_pairs(xy[batch, ::-1], length, 2 * length, grid, 0, grid.shape[0])
        if not len(cell):
            continue
        if gpu:
            order = np.argsort(cell, kind="stable")
            offsets = np.zeros(grid.shape[0] * grid.shape[1] + 1, dtype=np.uint32)
            np.cumsum(np.bincount(cell, minlength=len(offsets) - 1), out=offsets[1:])
            # Tiny displacements can disappear in float32 detector coordinates.
            origin = np.asarray(grid.origins[::-1])
            step = np.asarray(grid.widths[::-1]) / _TILE
            anchor = np.clip(np.floor((xy[batch] - origin) / step), 0, (nx - 1, ny - 1))
            offset = origin + (anchor + 0.5) * step - xy[batch]
            scaled = signal[batch] / length[:, None] / length[:, None]
            data = np.column_stack((offset, length, scaled[:, 0]))
            extra: tuple[np.ndarray, ...] = ()
            if channels == 3:
                tiny = np.finfo(np.float32).tiny
                if np.any(length < tiny) or np.any((signal[batch] != 0) & (np.abs(scaled) < tiny)):
                    raise RuntimeError("SPH smoothing length or RGB scale is too small for WebGPU float32.")
                extra = (scaled[:, 1:],)
            values = _gpu.compute(
                _gpu.SPH if channels == 1 else _gpu.SPH_RGB,
                len(result),
                data,
                offsets,
                point[order].astype(np.uint32),
                kernel_table(kernel),
                np.array([nx, _TILE, *step]),
                anchor,
                *extra,
            )
            result += values.reshape(result.shape)
        else:
            distance = np.sqrt(distance2)
            inside = distance < 2 * length[point]
            point = point[inside]
            weights = kernel_weights(distance[inside], length[point], kernel)
            indices = cell[inside]
            for channel in range(channels):
                result[:, channel] += np.bincount(
                    indices, weights=weights * signal[batch][point, channel], minlength=len(result)
                )
