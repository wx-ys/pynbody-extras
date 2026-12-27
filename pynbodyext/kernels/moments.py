"""Grouped weighted moments for sampled velocities and detached distributions."""

import numpy as np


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
