"""Grouped weighted moments for sampled velocities and detached distributions."""

from math import fsum

import numpy as np


def group_totals(group: np.ndarray, values: np.ndarray, size: int) -> np.ndarray:
    """Sum aligned signed values per integer group in [0, size), leaving empty groups at zero."""
    if np.ma.is_masked(group) or np.ma.is_masked(values):
        raise ValueError("Group labels and values must be complete.")
    if group.ndim != 1 or values.shape != group.shape or group.dtype.kind not in "iu":
        raise ValueError("Supply one integer group per value.")
    if np.any(group < 0) or np.any(group >= size):
        raise ValueError("Group labels must be in [0, size).")
    order = np.argsort(group, kind="stable")
    offsets = np.searchsorted(group[order], np.arange(size + 1))
    result = np.zeros(size)
    ordered = values[order]
    counts = np.diff(offsets)
    single = np.flatnonzero(counts == 1)
    result[single] = ordered[offsets[single]]
    for key in np.flatnonzero(counts > 1):
        result[key] = fsum(ordered[offsets[key] : offsets[key + 1]])
    return result


def effective_count(index: np.ndarray, w: np.ndarray, size: int) -> np.ndarray:
    """Compute (sum w)^2 / sum(w^2) for each group of nonnegative weights."""
    peak = w.max(initial=0.0)
    if not peak:
        return np.zeros(size)
    scaled = w / peak
    sums = np.bincount(index, scaled, minlength=size)
    squares = np.bincount(index, scaled**2, minlength=size)
    return np.divide(sums**2, squares, out=np.zeros(size), where=squares > 0)


def _bincount_nan(bins: np.ndarray, values: np.ndarray, nbins: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (counts, weighted_sums) of length *nbins*; counts dtype is intp."""
    counts = np.bincount(bins, minlength=nbins).astype(np.intp)
    sums = np.bincount(bins, weights=values, minlength=nbins)
    return counts, sums


def _scaled(values: np.ndarray, bins: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
    """Binary rescaling per group avoids overflow without shifting adjacent values."""
    values = values.astype(float, copy=False)
    peak = np.zeros(size)
    np.fmax.at(peak, bins, np.abs(values))
    exponent = np.frexp(peak)[1]
    return np.ldexp(values, -exponent[bins]), exponent


def _mean(v: np.ndarray, bins: np.ndarray, weights: np.ndarray | None, nbins: int) -> np.ndarray:
    denom = np.bincount(bins, weights=weights, minlength=nbins)
    sums = np.bincount(bins, weights=v if weights is None else v * weights, minlength=nbins)
    with np.errstate(invalid="ignore"):
        return np.divide(sums, denom, out=np.full(nbins, np.nan), where=denom != 0)


def grouped_mean(values: np.ndarray, bins: np.ndarray, weights: np.ndarray | None, nbins: int) -> np.ndarray:
    """Return one weighted mean per group and NaN for zero denominators."""
    scaled, exponent = _scaled(values, bins, nbins)
    w = None if weights is None else _scaled(weights, bins, nbins)[0]
    return np.ldexp(_mean(scaled, bins, w, nbins), exponent)


def _origins(values: np.ndarray, bins: np.ndarray, weights: np.ndarray | None, nbins: int) -> np.ndarray:
    """Choose the smallest sample among those with the largest weight magnitude."""
    if weights is not None:
        magnitude = np.abs(weights)
        peak = np.zeros(nbins)
        np.maximum.at(peak, bins, magnitude)
        values = np.where(magnitude == peak[bins], values, np.inf)
    origin = np.full(nbins, np.inf)
    np.minimum.at(origin, bins, values)
    return origin


def _centred_moments(
    scaled: np.ndarray, bins: np.ndarray, weights: np.ndarray | None, nbins: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    origin = _origins(scaled, bins, weights, nbins)
    residual = scaled - origin[bins]
    offset = _mean(residual, bins, weights, nbins)
    residual -= offset[bins]
    return origin, offset, np.sqrt(_mean(residual * residual, bins, weights, nbins))


def grouped_velocity_moments(
    values: np.ndarray, bins: np.ndarray, weights: np.ndarray, nbins: int
) -> tuple[np.ndarray, np.ndarray]:
    """Measure line-of-sight means and dispersions without losing a small gradient."""
    scaled, exponent = _scaled(values, bins, nbins)
    w = _scaled(weights, bins, nbins)[0]
    with np.errstate(invalid="ignore", divide="ignore"):
        origin, offset, sigma = _centred_moments(scaled, bins, w, nbins)
        # Like-signed values within a factor of two subtract exactly.
        # Keep the direct sum if a positive-weight value falls outside it.
        ref = origin[bins]
        far = (w > 0) & (np.abs(scaled - ref) > np.minimum(np.abs(scaled), np.abs(ref)))
        mean = origin + offset
        if far.any():
            direct = np.zeros(nbins, dtype=bool)
            direct[bins[far]] = True
            mean[direct] = _mean(scaled, bins, w, nbins)[direct]
        return np.ldexp(mean, exponent), np.ldexp(sigma, exponent)


def grouped_dispersion(values: np.ndarray, bins: np.ndarray, weights: np.ndarray | None, nbins: int) -> np.ndarray:
    """Compute per-bin population dispersions from centred residuals with optional weights."""
    scaled, exponent = _scaled(values, bins, nbins)
    w = None if weights is None else _scaled(weights, bins, nbins)[0]
    with np.errstate(invalid="ignore", divide="ignore"):
        _, _, sigma = _centred_moments(scaled, bins, w, nbins)
        return np.ldexp(sigma, exponent)


def merge_moments(
    total: np.ndarray,
    mean: np.ndarray,
    m2: np.ndarray,
    incoming: np.ndarray,
    velocity: np.ndarray,
    variance: np.ndarray,
) -> None:
    """Merge weighted local distributions into an accumulator in place."""
    updated = total + incoming
    fraction = np.divide(incoming, updated, out=np.zeros_like(incoming), where=updated > 0)
    delta = velocity - mean
    m2 += incoming * variance + total * fraction * delta**2
    mean += fraction * delta
    total[:] = updated


def _gaussian_weights(sigma: float, radius: int) -> np.ndarray:
    offset = np.arange(-radius, radius + 1)
    kernel = np.exp(-0.5 * (offset / sigma) ** 2)
    return kernel / kernel.sum()


def gaussian_effective_count(index: np.ndarray, w: np.ndarray, flux: np.ndarray, sigma: float) -> np.ndarray:
    """Compute the effective number of particles after reflected detector smoothing."""
    radius = int(4 * sigma + 0.5)
    if not radius:
        return effective_count(index, w, flux.size).reshape(flux.shape)
    peak = w.max(initial=0.0)
    if not peak:
        return np.zeros(flux.shape)
    from scipy.sparse import coo_matrix

    kernel = _gaussian_weights(sigma, radius)
    squares = np.bincount(index, (w / peak) ** 2, minlength=flux.size).reshape(flux.shape)
    for size in flux.shape:
        padded = np.pad(np.arange(size), radius, mode="symmetric")
        columns = np.lib.stride_tricks.sliding_window_view(padded, len(kernel))
        rows = np.repeat(np.arange(size), len(kernel))
        # Sum the reflected copies of each source pixel before squaring.
        operator = coo_matrix((np.tile(kernel, size), (rows, columns.ravel())), shape=(size, size)).tocsr()
        operator.data **= 2
        squares = (operator @ squares).T
    return np.divide((flux / peak) ** 2, squares, out=np.zeros_like(squares), where=squares > 0)


def _gaussian_axis(
    weight: np.ndarray, mean: np.ndarray, variance: np.ndarray, kernel: np.ndarray, axis: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Merge distributions in kernel order using cache-sized horizontal strips."""
    radius = len(kernel) // 2
    pads = [(0, 0), (0, 0)]
    pads[axis] = (radius, radius)
    # Symmetric padding repeats the boundary pixel (half-sample reflection).
    w, v, s2 = (np.pad(a, pads, mode="symmetric") for a in (weight, mean, variance))
    height, width = weight.shape
    total, mu, moment = (np.zeros_like(weight) for _ in range(3))
    step = max(1, 8192 // width)
    for start in range(0, height, step):
        stop = min(start + step, height)
        out = slice(start, stop)
        for k, factor in enumerate(kernel):
            src = (slice(start + k, stop + k), slice(None)) if axis == 0 else (out, slice(k, k + width))
            merge_moments(total[out], mu[out], moment[out], factor * w[src], v[src], s2[src])
    np.divide(moment, total, out=moment, where=total > 0)
    return total, mu, moment


def gaussian_moments(
    weight: np.ndarray, mean: np.ndarray, dispersion: np.ndarray, sigma: float
) -> tuple[np.ndarray, np.ndarray]:
    """Pool moment maps with the reflected separable four-sigma Gaussian."""
    radius = int(4 * sigma + 0.5)
    if not radius or not weight.any():
        return mean, dispersion
    kernel = _gaussian_weights(sigma, radius)
    # Reflections at an artificial edge see only the empty margin.
    bounds = []
    for axis in (1, 0):
        occupied = np.flatnonzero(weight.any(axis=axis))
        bounds.append(slice(max(0, occupied[0] - radius), occupied[-1] + radius + 1))
    src = tuple(bounds)
    w = weight[src]
    v = np.where(w > 0, mean[src], 0.0)
    variance = np.where(w > 0, dispersion[src], 0.0) ** 2
    for axis in (0, 1):
        w, v, variance = _gaussian_axis(w, v, variance, kernel, axis)
    mu = np.full_like(mean, np.nan)
    disp = np.full_like(dispersion, np.nan)
    mu[src] = np.where(w > 0, v, np.nan)
    np.sqrt(variance, out=disp[src], where=w > 0)
    return mu, disp
