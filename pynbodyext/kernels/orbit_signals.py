"""Sparse, extensive time integrals on existing spatial axes and orthographic detectors."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.sparse import csc_matrix as Matrix

from pynbodyext.kernels.intervals import SampleAxis, assign_intervals
from pynbodyext.kernels.kinematics import psf_stencil
from pynbodyext.util.camera import Camera, point_pixels

if TYPE_CHECKING:
    from collections.abc import Mapping


def seeing(kernel: np.ndarray | None, shape: tuple[int, ...]) -> Matrix | None:
    """Return the linear map of the same finite-image PSF used by projected kinematics."""
    if kernel is None:
        return None
    grid = np.arange(np.prod(shape)).reshape(shape)
    rows, cols, values = [], [], []
    for fraction, src, dst in psf_stencil(kernel, shape):
        rows.append(grid[dst].ravel())
        cols.append(grid[src].ravel())
        values.append(np.full(grid[src].size, fraction))
    if not rows:
        return Matrix((grid.size, grid.size))
    return Matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))), shape=(grid.size, grid.size))


def _indices(points: np.ndarray, geometry: Mapping[str, Any]) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    q, v = points[:, :3], points[:, 3:]
    if geometry["camera"] is not None:
        camera = Camera.from_dict(geometry["camera"])
        nx, ny = camera.resolution
        axes = np.stack((camera.horizontal, camera.vertical, camera.normal))
        size = np.array([np.ptp(np.asarray(e)) for e in camera.edges] + [camera.depth])
        pixels = point_pixels(q - camera.center, axes, size, nx, ny)
        return pixels, {"v": v @ camera.normal - geometry["systemic_velocity"]}
    labels = np.zeros(len(q), dtype=np.intp)
    valid = np.ones(len(q), dtype=bool)
    for coordinate, edges, closed in zip(q.T, geometry["edges"], geometry["closed"], strict=True):
        values = np.asarray(edges)
        cell, keep = assign_intervals(coordinate, values[:-1], values[1:], include_rightmost=closed)
        valid &= keep
        labels = labels * (len(values) - 1) + cell
    labels[~valid] = -1
    return labels, {"vx": v[:, 0], "vy": v[:, 1], "vz": v[:, 2]}


def _histogram(
    pixels: np.ndarray,
    column: np.ndarray,
    weight: np.ndarray,
    los: np.ndarray,
    edges: np.ndarray,
    shape: tuple[int, int],
    mix: Matrix | None,
) -> Matrix:
    """Apply seeing on the spatial dimension only, with channels kept independent."""
    channels = SampleAxis(np.asarray(edges))
    index, use = channels.assign(los)
    bins, n = channels.nbins, shape[1]
    rows = pixels[use]
    matrix = Matrix((weight[use], (rows, column[use] * bins + index[use])), shape=(shape[0], n * bins))
    blurred = matrix if mix is None else mix @ matrix
    coo = blurred.tocoo()
    return Matrix((coo.data, (coo.row * bins + coo.col % bins, coo.col // bins)), shape=(shape[0] * bins, n))


def deposit(
    phase: np.ndarray,
    dwell: np.ndarray,
    valid: np.ndarray,
    scale: np.ndarray,
    tags: Mapping[str, np.ndarray],
    geometry: Mapping[str, Any],
    mix: Matrix | None,
) -> tuple[dict[str, Matrix], dict[str, np.ndarray]]:
    """Accumulate one block. Never renormalize a column after an aperture cut.

    The phase array has layout (orbits, times, 6). For particle targets use
    one column with the individual particle weights in place of dwell.
    """
    n, k, _ = phase.shape
    rows = int(np.prod(geometry["shape"]))
    labels, speeds = _indices(phase.reshape(-1, 6), geometry)
    selected = ((labels >= 0) & (labels < rows) & np.repeat(valid, k)).nonzero()[0]
    pixel, column = labels[selected], selected // k
    amount = dwell[selected % k]
    weight = amount * scale[column]
    shape = (rows, n)

    def accumulate(values: np.ndarray) -> Matrix:
        matrix = Matrix((values, (pixel, column)), shape=shape)
        if mix is not None:
            matrix = mix @ matrix
        matrix.eliminate_zeros()
        if not np.isfinite(matrix.data).all():
            raise ValueError("Nonfinite orbit contribution.")
        return matrix

    result = {"F": accumulate(weight)}
    if geometry["moments"]:
        channels = list(speeds)
        for i, name in enumerate(channels):
            speed = speeds[name][selected]
            result["F" + name] = accumulate(weight * speed)
            result["F" + name + "2"] = accumulate(weight * speed**2)
            for other in channels[i + 1 :]:
                result["F" + name + other] = accumulate(weight * speed * speeds[other][selected])
    for key, tag in tags.items():
        result["F" + key] = accumulate(weight * np.asarray(tag).reshape(-1)[selected])
    inside = np.bincount(column, weights=amount, minlength=n)
    coverage = np.asarray(result["F"].sum(axis=0)).ravel() / scale
    budget = {"inside": inside, "outside": dwell.sum() - inside, "coverage": coverage, "psf_loss": inside - coverage}
    if geometry["velocity_edges"] is not None:
        hist = _histogram(pixel, column, weight, speeds["v"][selected], geometry["velocity_edges"], shape, mix)
        result["losvd"] = hist
        budget["velocity_loss"] = coverage - np.asarray(hist.sum(axis=0)).ravel() / scale
    for key, values in budget.items():
        # Differences between bin reductions can leave a small signed roundoff.
        budget[key] = np.where(valid, np.maximum(values, 0.0), np.nan)
    return result, budget


def pack(matrices: Mapping[str, Matrix]) -> dict[str, np.ndarray]:
    """Expose compressed columns as portable arrays without pickling sparse objects."""
    arrays = {}
    for field, matrix in matrices.items():
        arrays[field] = matrix.data
        arrays[field + "_indices"] = matrix.indices
        arrays[field + "_indptr"] = matrix.indptr
    return arrays


def unpack(arrays: Mapping[str, np.ndarray], field: str, shape: tuple[int, int]) -> Matrix:
    """Restore a sparse matrix without expanding unvisited cells."""
    data, index, ptr = arrays[field], arrays[field + "_indices"], arrays[field + "_indptr"]
    if (
        data.ndim != 1
        or index.shape != data.shape
        or ptr.shape != (shape[1] + 1,)
        or index.dtype.kind != "i"
        or ptr.dtype.kind != "i"
        or ptr[0] != 0
        or ptr[-1] != len(data)
        or np.any(ptr[1:] < ptr[:-1])
        or np.any(index < 0)
        or np.any(index >= shape[0])
    ):
        raise ValueError("Malformed sparse orbit columns.")
    return Matrix((data, index, ptr), shape=shape)
