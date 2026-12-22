"""Apply sparse interpolation and accumulate each site's effective volume."""

from math import fsum

import numpy as np

from . import transfer

_Stencil = tuple[np.ndarray, np.ndarray, np.ndarray]


def _check(csr: _Stencil, data: np.ndarray, n_sites: int) -> None:
    offsets, ids, weights = csr
    for array, dtype in ((offsets, np.intp), (ids, np.intp), (weights, np.float64), (data, np.float64)):
        if (
            not isinstance(array, np.ndarray)
            or array.ndim != 1
            or array.dtype != dtype
            or not array.flags.c_contiguous
            or not array.flags.aligned
        ):
            raise ValueError("Supply aligned, contiguous vectors of native indices and float64 values.")
    if (
        not len(offsets)
        or offsets[0] != 0
        or offsets[-1] != len(ids)
        or len(ids) != len(weights)
        or np.any(offsets[:-1] > offsets[1:])
        or np.any((ids < 0) | (ids >= n_sites))
        or not np.all(np.isfinite(weights) & (weights >= 0))
    ):
        raise ValueError("Invalid sparse interpolation offsets, site indices or weights.")


def _replay(weights: np.ndarray, values: np.ndarray, terms: np.ndarray) -> float:
    """Compensate cancellation and rescale a rounded partition near float64 limits."""
    if np.isfinite(terms).all():
        try:
            return fsum(terms)
        except OverflowError:
            pass
    positive = weights > 0
    scale = np.max(np.abs(values[positive]))
    scaled = np.sum(weights[positive] * (values[positive] / scale))
    if abs(weights.sum() - 1) <= 64 * np.finfo(float).eps:
        scaled = np.clip(scaled, -1, 1)
    return float(scale * scaled)


def sample(csr: _Stencil, values: np.ndarray) -> np.ndarray:
    """Apply each row to a scalar field, leaving unsupported or missing samples as NaN."""
    kernel = transfer._volume_kernel("viz_sample_weights")
    if kernel is not None:
        return kernel(*csr, values)
    if not isinstance(values, np.ndarray):
        raise TypeError("Supply a native floating-point vector.")
    _check(csr, values, values.size)
    offsets, ids, weights = csr
    out = np.full(len(offsets) - 1, np.nan)
    if not len(ids):
        return out
    rows = np.flatnonzero(offsets[1:] > offsets[:-1])
    starts = offsets[rows]
    fields = np.asarray(values)[ids]
    positive = weights > 0
    valid = np.logical_or.reduceat(positive, starts) & ~np.logical_or.reduceat(positive & ~np.isfinite(fields), starts)
    with np.errstate(over="ignore", invalid="ignore"):
        terms = np.multiply(fields, weights, out=np.zeros_like(weights), where=positive)
        sums = np.add.reduceat(terms, starts)
        magnitude = np.add.reduceat(np.abs(terms), starts)
        out[rows[valid]] = sums[valid]
        replay = valid & (~np.isfinite(sums) | (np.abs(sums) < 1e-3 * magnitude))
        for row in rows[replay]:
            s = slice(offsets[row], offsets[row + 1])
            out[row] = _replay(weights[s], fields[s], terms[s])
    return out


def support(csr: _Stencil, voxel_volumes: np.ndarray, n_sites: int) -> np.ndarray:
    """Accumulate the transpose of the interpolation stencil times voxel volumes."""
    if (
        isinstance(n_sites, (bool, np.timedelta64))
        or not isinstance(n_sites, (int, np.integer))
        or not 0 <= int(n_sites) <= np.iinfo(np.intp).max // np.dtype(float).itemsize
    ):
        raise ValueError("Supply a nonnegative representable site count.")
    kernel = transfer._volume_kernel("viz_weight_support")
    if kernel is not None:
        return kernel(*csr, voxel_volumes, int(n_sites))
    _check(csr, voxel_volumes, n_sites)
    offsets, ids, weights = csr
    dv = np.asarray(voxel_volumes)
    if len(dv) != len(offsets) - 1 or not np.all(np.isfinite(dv) & (dv > 0)):
        raise ValueError("Supply one positive finite volume per interpolation row.")
    out = np.zeros(n_sites)
    if len(ids):
        # Group repeated sites for pairwise summation over large supports.
        order = np.argsort(ids, kind="stable")
        keys = ids[order]
        starts = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1]])
        with np.errstate(over="ignore"):
            terms = weights * np.repeat(dv, np.diff(offsets))
            out[keys[starts]] = np.add.reduceat(terms[order], starts)
        if not np.isfinite(out).all():
            raise ValueError("Non-finite interpolation support volume.")
    return out
