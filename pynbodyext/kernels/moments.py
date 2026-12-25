"""Grouped weighted moments for sampled velocities and detached distributions."""

import numpy as np


def _bincount_nan(bins: np.ndarray, values: np.ndarray, nbins: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (counts, weighted_sums) of length *nbins*; counts dtype is intp."""
    counts = np.bincount(bins, minlength=nbins).astype(np.intp)
    sums = np.bincount(bins, weights=values, minlength=nbins)
    return counts, sums


def grouped_mean(values: np.ndarray, bins: np.ndarray, weights: np.ndarray | None, nbins: int) -> np.ndarray:
    """Divide each bin's sum by its count or total weight, returning NaN for zero denominators."""
    v = values.astype(float, copy=False)
    if weights is None:
        denom, sums = _bincount_nan(bins, v, nbins)
    else:
        w = weights.astype(float, copy=False)
        denom = np.bincount(bins, weights=w, minlength=nbins)
        sums = np.bincount(bins, weights=v * w, minlength=nbins)
    with np.errstate(invalid="ignore"):
        return np.divide(sums, denom, out=np.full(nbins, np.nan), where=denom != 0)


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


def grouped_dispersion(values: np.ndarray, bins: np.ndarray, weights: np.ndarray | None, nbins: int) -> np.ndarray:
    """Compute per-bin population dispersions from centred residuals with optional weights."""
    with np.errstate(invalid="ignore", divide="ignore"):
        residual = values - _origins(values, bins, weights, nbins)[bins]
        residual -= grouped_mean(residual, bins, weights, nbins)[bins]
        return np.sqrt(grouped_mean(residual * residual, bins, weights, nbins))
