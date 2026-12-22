"""Apply sparse interpolation and accumulate each site's effective volume."""

from math import fsum, isfinite

import numpy as np

from . import transfer

_Stencil = tuple[np.ndarray, np.ndarray, np.ndarray]


def _check_vector(array: np.ndarray, dtype: type[np.generic] = np.float64) -> None:
    if (
        not isinstance(array, np.ndarray)
        or array.ndim != 1
        or array.dtype != dtype
        or not array.flags.c_contiguous
        or not array.flags.aligned
    ):
        raise ValueError("Supply aligned, contiguous vectors of native indices and float64 values.")


def _check(csr: _Stencil, n_sites: int) -> None:
    offsets, ids, weights = csr
    _check_vector(offsets, np.intp)
    _check_vector(ids, np.intp)
    _check_vector(weights)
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
    return _apply(csr, (values,))[0]


def sample_many(csr: _Stencil, values: tuple[np.ndarray, ...]) -> np.ndarray:
    """Apply shared rows to borrowed scalar columns, returning a field-by-row array."""
    kernel = transfer._volume_kernel("viz_sample_weights_many")
    if kernel is not None:
        return kernel(*csr, values)
    return _apply(csr, values)


def _apply(csr: _Stencil, values: tuple[np.ndarray, ...]) -> np.ndarray:
    if not isinstance(values, tuple) or not values:
        raise ValueError("Supply a nonempty tuple of interpolation fields.")
    for field in values:
        _check_vector(field)
        if field.size != values[0].size:
            raise ValueError("Supply one value per site in every field.")
    _check(csr, values[0].size)
    offsets, ids, weights = csr
    out = np.full((len(values), len(offsets) - 1), np.nan)
    if not len(ids):
        return out
    rows = np.flatnonzero(offsets[1:] > offsets[:-1])
    starts = offsets[rows]
    positive = weights > 0
    supported = np.logical_or.reduceat(positive, starts)
    with np.errstate(over="ignore", invalid="ignore"):
        for field, dst in zip(values, out, strict=True):
            data = np.asarray(field)[ids]
            valid = supported & ~np.logical_or.reduceat(positive & ~np.isfinite(data), starts)
            terms = np.multiply(data, weights, out=np.zeros_like(weights), where=positive)
            sums = np.add.reduceat(terms, starts)
            magnitude = np.add.reduceat(np.abs(terms), starts)
            dst[rows[valid]] = sums[valid]
            replay = valid & (~np.isfinite(sums) | (np.abs(sums) < 1e-3 * magnitude))
            for row in rows[replay]:
                s = slice(offsets[row], offsets[row + 1])
                dst[row] = _replay(weights[s], data[s], terms[s])
    return out


def _check_support(csr: _Stencil, dv: np.ndarray, n_sites: int) -> None:
    _check_vector(dv)
    _check(csr, n_sites)
    if len(dv) != len(csr[0]) - 1 or not np.all(np.isfinite(dv) & (dv > 0)):
        raise ValueError("Supply one positive finite volume per interpolation row.")


def accumulate(csr: _Stencil, dv: np.ndarray, norm: np.ndarray, correction: np.ndarray) -> None:
    """Update per-site support in place, carrying Kahan roundoff through ordered batches.

    Start with two disjoint zero vectors. Read the running result from norm.
    If a sum overflows, discard both accumulators.
    """
    kernel = transfer._volume_kernel("viz_accumulate_support")
    if kernel is not None:
        kernel(*csr, dv, norm, correction)
        return
    _check_vector(norm)
    _check_vector(correction)
    if len(norm) != len(correction) or not norm.flags.writeable or not correction.flags.writeable:
        raise ValueError("Supply two writable interpolation vectors of equal size.")
    _check_support(csr, dv, len(norm))
    if np.shares_memory(norm, correction) or any(
        np.shares_memory(out, src) for out in (norm, correction) for src in (*csr, dv)
    ):
        raise ValueError("Interpolation accumulators must not overlap inputs or each other.")
    offsets, ids, weights = csr
    with np.errstate(over="ignore"):
        terms = weights * np.repeat(np.asarray(dv), np.diff(offsets))
    sums, errors = np.asarray(norm), np.asarray(correction)
    for site, contribution in zip(ids, terms, strict=True):
        old = float(sums[site])
        term = float(contribution) - float(errors[site])
        total = old + term
        if not isfinite(total):
            raise ValueError("Non-finite interpolation support volume.")
        errors[site] = (total - old) - term
        sums[site] = total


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
    _check_support(csr, voxel_volumes, n_sites)
    offsets, ids, weights = csr
    dv = np.asarray(voxel_volumes)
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
