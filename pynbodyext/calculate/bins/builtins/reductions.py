"""Standard particle reductions and their optional all-bin kernels."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
from pynbody.units import NoUnit

from pynbodyext.calculate.bins._stat_core import BinStatisticBase
from pynbodyext.calculate.bins._weighted_quantiles import _as_float, weighted_percentiles


def _weighted_mean(arr: np.ndarray, weights: np.ndarray | None) -> float:
    if weights is None:
        return float(np.mean(arr))
    w = _as_float(weights)
    denom = float(np.sum(w))
    if denom == 0.0:
        return float("nan")
    return float(np.sum(arr * w) / denom)


def _bincount_nan(bins: np.ndarray, values: np.ndarray, nbins: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (counts, weighted_sums) of length *nbins*; counts dtype is intp."""
    counts = np.bincount(bins, minlength=nbins).astype(np.intp)
    sums = np.bincount(bins, weights=values, minlength=nbins)
    return counts, sums


# ---------------------------------------------------------------------------
# Built-in statistics
# ---------------------------------------------------------------------------


class Mean(BinStatisticBase):
    """Weighted arithmetic mean."""

    example_name = "mean"

    def __call__(self, arr: np.ndarray, weight: np.ndarray | None) -> float:
        if len(arr) == 0:
            return float("nan")
        return _weighted_mean(_as_float(arr), weight)

    def vectorized_call(
        self, values: np.ndarray, bins: np.ndarray, weights: np.ndarray | None, nbins: int
    ) -> np.ndarray:
        v = values.astype(float, copy=False)
        if weights is None:
            denom, sums = _bincount_nan(bins, v, nbins)
        else:
            w = weights.astype(float, copy=False)
            denom = np.bincount(bins, weights=w, minlength=nbins)
            sums = np.bincount(bins, weights=v * w, minlength=nbins)
        with np.errstate(invalid="ignore"):
            return np.divide(sums, denom, out=np.full(nbins, np.nan), where=denom != 0)

    @classmethod
    def valid(cls, key: str) -> Mean | None:
        return cls(key) if key.lower() == "mean" else None


class Sum(BinStatisticBase):
    """Sum of values, multiplied by the supplied weights when present."""

    example_name = "sum"

    def output_units(self, units: Any, weight_units: Any) -> Any:
        if weight_units is None or isinstance(weight_units, NoUnit):
            return units
        return weight_units if units is None or isinstance(units, NoUnit) else units * weight_units

    def __call__(self, arr: np.ndarray, weight: np.ndarray | None) -> float:
        if len(arr) == 0:
            return float("nan")
        values = _as_float(arr)
        return float(np.sum(values if weight is None else values * _as_float(weight)))

    def vectorized_call(
        self, values: np.ndarray, bins: np.ndarray, weights: np.ndarray | None, nbins: int
    ) -> np.ndarray:
        v = values.astype(float, copy=False)
        if weights is not None:
            v = v * weights
        counts, sums = _bincount_nan(bins, v, nbins)
        return np.where(counts > 0, sums, np.nan)

    @classmethod
    def valid(cls, key: str) -> Sum | None:
        return cls(key) if key.lower() == "sum" else None


class Percentile(BinStatisticBase):
    """Weighted/unweighted percentile.  Matches keys like ``p16``, ``p84``."""

    example_name = "p16"

    def __init__(self, key: str, percentile: float) -> None:
        super().__init__(key)
        self.percentile = percentile

    def __call__(self, arr: np.ndarray, weight: np.ndarray | None) -> float:
        if len(arr) == 0:
            return float("nan")
        a = _as_float(arr)
        if weight is None:
            return float(np.percentile(a, self.percentile))
        return float(weighted_percentiles(a, _as_float(weight), self.percentile))

    @classmethod
    def valid(cls, key: str) -> Percentile | None:
        m = re.fullmatch(r"p(\d{1,3}(?:\.\d+)?)", key.lower())
        if m:
            pct = float(m.group(1))
            if 0.0 <= pct <= 100.0:
                return cls(key, pct)
        return None


class Median(BinStatisticBase):
    """Median (equivalent to p50)."""

    example_name = "median"
    percentile = 50.0

    def __call__(self, arr: np.ndarray, weight: np.ndarray | None) -> float:
        return Percentile("p50", self.percentile)(arr, weight)

    @classmethod
    def valid(cls, key: str) -> Median | None:
        return cls(key) if key.lower() in {"median", "med"} else None


class RMS(BinStatisticBase):
    """Root-mean-square."""

    example_name = "rms"

    def __call__(self, arr: np.ndarray, weight: np.ndarray | None) -> float:
        if len(arr) == 0:
            return float("nan")
        a = _as_float(arr)
        if weight is None:
            return float(np.sqrt(np.mean(a * a)))
        w = _as_float(weight)
        denom = float(np.sum(w))
        if denom == 0.0:
            return float("nan")
        return float(np.sqrt(np.sum(a * a * w) / denom))

    def vectorized_call(
        self, values: np.ndarray, bins: np.ndarray, weights: np.ndarray | None, nbins: int
    ) -> np.ndarray:
        v = values.astype(float, copy=False)
        with np.errstate(invalid="ignore"):
            return np.sqrt(Mean("mean").vectorized_call(v * v, bins, weights, nbins))

    @classmethod
    def valid(cls, key: str) -> RMS | None:
        return cls(key) if key.lower() == "rms" else None


class Dispersion(BinStatisticBase):
    """Population dispersion from the weighted mean of squared deviations.

    Work relative to a sample in each bin so a large offset cannot round
    away the mean of a small spread. A particle with negligible weight
    should not set the velocity origin for the rest of the bin.
    """

    example_name = "disp"

    def __call__(self, arr: np.ndarray, weight: np.ndarray | None) -> float:
        if len(arr) == 0:
            return float("nan")
        values = _as_float(arr)
        origin = values.flat[0 if weight is None else np.argmax(np.abs(weight))]
        with np.errstate(invalid="ignore", divide="ignore"):
            residual = values - origin
            residual -= _weighted_mean(residual, weight)
            return float(np.sqrt(_weighted_mean(residual * residual, weight)))

    @staticmethod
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

    def vectorized_call(
        self, values: np.ndarray, bins: np.ndarray, weights: np.ndarray | None, nbins: int
    ) -> np.ndarray:
        mean = Mean("mean")
        with np.errstate(invalid="ignore", divide="ignore"):
            residual = values - self._origins(values, bins, weights, nbins)[bins]
            residual -= mean.vectorized_call(residual, bins, weights, nbins)[bins]
            return np.sqrt(mean.vectorized_call(residual * residual, bins, weights, nbins))

    @classmethod
    def valid(cls, key: str) -> Dispersion | None:
        return cls(key) if key.lower() in {"disp", "dispersion"} else None
