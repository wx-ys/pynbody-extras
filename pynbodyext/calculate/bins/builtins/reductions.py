"""Standard particle reductions and their optional all-bin kernels."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
from pynbody.units import NoUnit, Unit

from pynbodyext.calculate.bins._stat_core import BinStatisticBase
from pynbodyext.calculate.bins._weighted_quantiles import _as_float, grouped_percentiles, weighted_percentiles
from pynbodyext.util.arrays import has_negative_weight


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
    """Reduce a particle sample to its weighted arithmetic mean.

    Parameters
    ----------
    key : str
        Registered terminal token for this reduction, such as "mean".

    Returns
    -------
    float
        Calling the instance with a numerical values array and weights or None
        returns a scalar. An empty input gives NaN.

    See Also
    --------
    Sum : Accumulate weighted values without dividing by total weight.

    Notes
    -----
    Compute sum(w x)/sum(w), with w = 1 for uniform weighting. A zero total weight
    gives NaN. Per-bin queries preserve the measured field units. Pass finite
    pairs when calling the numerical reducer directly.

    Examples
    --------
    Use a finite sample with explicit nonnegative weights.

    >>> import numpy as np
    >>> from pynbodyext.calculate.bins.statistics import Mean
    >>> x = np.array([1.0, 3.0])
    >>> w = np.array([1.0, 3.0])
    >>> mean = Mean("mean")
    >>> np.testing.assert_allclose(mean(x, w), 2.5)
    >>> np.testing.assert_allclose(mean(x, None), 2)
    """

    example_name = "mean"

    def __call__(self, arr: np.ndarray, weight: np.ndarray | None) -> float:
        """Return the arithmetic or weighted mean, with NaN for empty bins or zero total weight."""
        if len(arr) == 0:
            return float("nan")
        return _weighted_mean(_as_float(arr), weight)

    def vectorized_call(
        self, values: np.ndarray, bins: np.ndarray, weights: np.ndarray | None, nbins: int
    ) -> np.ndarray:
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

    @classmethod
    def valid(cls, key: str) -> Mean | None:
        """Match the mean token without regard to case."""
        return cls(key) if key.lower() == "mean" else None


class Sum(BinStatisticBase):
    """Sum particle values with optional multiplicative weights.

    Parameters
    ----------
    key : str
        Registered terminal token for this reduction, such as "sum".

    Returns
    -------
    float
        Calling the instance with a numerical values array and weights or None
        returns a scalar. An empty input gives NaN.

    See Also
    --------
    Mean : Normalize the same sum by the total weight.

    Notes
    -----
    Compute sum(w x), using w = 1 for an unweighted sample. A signed sum can
    cancel to zero. In a grid query the product carries both field and weight
    units. Supply finite arrays to the low-level reducer.

    Examples
    --------
    Use a finite sample with explicit nonnegative weights.

    >>> import numpy as np
    >>> from pynbodyext.calculate.bins.statistics import Sum
    >>> x = np.array([1.0, 3.0])
    >>> w = np.array([1.0, 3.0])
    >>> total = Sum("sum")
    >>> np.testing.assert_allclose(total(x, w), 10)
    >>> np.testing.assert_allclose(total(x, None), 4)
    """

    example_name = "sum"

    def output_units(self, units: Any, weight_units: Any) -> Any:
        """Combine the field and weight units for a weighted sum, ignoring unspecified units."""
        if weight_units is None or isinstance(weight_units, NoUnit):
            return units
        return weight_units if units is None or isinstance(units, NoUnit) else units * weight_units

    def __call__(self, arr: np.ndarray, weight: np.ndarray | None) -> float:
        """Sum values or value-weight products, returning NaN for an empty bin."""
        if len(arr) == 0:
            return float("nan")
        values = _as_float(arr)
        return float(np.sum(values if weight is None else values * _as_float(weight)))

    def vectorized_call(
        self, values: np.ndarray, bins: np.ndarray, weights: np.ndarray | None, nbins: int
    ) -> np.ndarray:
        """Accumulate optionally weighted sums by bin index and mark empty bins with NaN."""
        v = values.astype(float, copy=False)
        if weights is not None:
            v = v * weights
        counts, sums = _bincount_nan(bins, v, nbins)
        return np.where(counts > 0, sums, np.nan)

    @classmethod
    def valid(cls, key: str) -> Sum | None:
        """Match the sum token without regard to case."""
        return cls(key) if key.lower() == "sum" else None


class Percentile(BinStatisticBase):
    """Interpolate a particle percentile with optional legacy weighting.

    Parameters
    ----------
    key : str
        Registered terminal token for this reduction, such as "p16" or "p84".
    percentile : float
        Percentage in [0, 100] matching the query token.

    Returns
    -------
    float
        Calling the instance with a numerical values array and weights or None
        returns a scalar. An empty input gives NaN.

    See Also
    --------
    weighted_percentiles : Compare legacy and inverse CDF conventions.

    Notes
    -----
    For sorted values x_i with positive weights w_i, let C_i be the inclusive
    cumulative weight. Legacy interpolation uses coordinates (C_i - w_1)/(C_n -
    w_1) and linearly interpolates x at percentile/100. A single supported point
    returns its own value.

    Without weights, use NumPy linear interpolation on finite values at fractional
    zero-based rank (n - 1) percentile/100. A weighted grid query using icdf
    instead selects an observed value.

    Examples
    --------
    Use a finite sample with explicit nonnegative weights.

    >>> import numpy as np
    >>> from pynbodyext.calculate.bins.statistics import Percentile
    >>> x = np.array([1.0, 3.0])
    >>> w = np.array([1.0, 3.0])
    >>> q = Percentile("p25", 25)
    >>> np.testing.assert_allclose(q(x, w), 1.5)
    >>> np.testing.assert_allclose(q(x, None), 1.5)
    """

    example_name = "p16"

    def __init__(self, key: str, percentile: float) -> None:
        super().__init__(key)
        self.percentile = percentile

    def __call__(self, arr: np.ndarray, weight: np.ndarray | None) -> float:
        """Compute the requested percentile of finite values or use the weighted percentile estimator."""
        if len(arr) == 0:
            return float("nan")
        a = _as_float(arr)
        if weight is None:
            a = a[np.isfinite(a)]
            if not len(a):
                return float("nan")
            if np.max(np.abs(a)) > np.finfo(float).max / 2:
                return float(np.percentile(a * 0.5, self.percentile) * 2)
            return float(np.percentile(a, self.percentile))
        return float(weighted_percentiles(a, _as_float(weight), self.percentile))

    @classmethod
    def valid(cls, key: str) -> Percentile | None:
        """Parse a p-prefixed integer or decimal percentile in the inclusive range 0 to 100."""
        m = re.fullmatch(r"p(\d{1,3}(?:\.\d+)?)", key.lower())
        if m:
            pct = float(m.group(1))
            if 0.0 <= pct <= 100.0 and not (
                m.group(1).partition(".")[0] == "100" and m.group(1).partition(".")[2].strip("0")
            ):
                return cls(key, pct)
        return None


class Median(BinStatisticBase):
    """Compute the interpolated 50th percentile of particle values.

    Parameters
    ----------
    key : str
        Registered terminal token for this reduction, such as "median" or "med".

    Returns
    -------
    float
        Calling the instance with a numerical values array and weights or None
        returns a scalar. An empty input gives NaN.

    See Also
    --------
    Percentile : Specify a different interpolation level.

    Notes
    -----
    This is the p50 reduction. With weights, interpolation shifts cumulative
    weights by the first supported weight. Two distinct supported values therefore
    return their midpoint irrespective of relative weights. Choose icdf50 for the
    first value reaching half the total weight.

    Examples
    --------
    Use a finite sample with explicit nonnegative weights.

    >>> import numpy as np
    >>> from pynbodyext.calculate.bins.statistics import Median
    >>> x = np.array([1.0, 3.0])
    >>> w = np.array([1.0, 3.0])
    >>> median = Median("median")
    >>> np.testing.assert_allclose(median(x, w), 2)
    >>> np.testing.assert_allclose(median(x, None), 2)
    """

    example_name = "median"
    percentile = 50.0

    def __call__(self, arr: np.ndarray, weight: np.ndarray | None) -> float:
        """Evaluate the fiftieth percentile with the supplied optional weights."""
        return Percentile("p50", self.percentile)(arr, weight)

    @classmethod
    def valid(cls, key: str) -> Median | None:
        """Recognize median and med as case-insensitive median tokens."""
        return cls(key) if key.lower() in {"median", "med"} else None


class RMS(BinStatisticBase):
    """Compute the root mean square about zero, optionally weighted.

    Parameters
    ----------
    key : str
        Registered terminal token for this reduction, such as "rms".

    Returns
    -------
    float
        Calling the instance with a numerical values array and weights or None
        returns a scalar. An empty input gives NaN.

    See Also
    --------
    Dispersion : Remove the sample mean before squaring.

    Notes
    -----
    Return sqrt(sum(w x²)/sum(w)) with unit weights when omitted. The result
    includes bulk motion for a velocity field. A zero total weight gives NaN. Pass
    finite pairs to the direct reducer.

    Examples
    --------
    Use a finite sample with explicit nonnegative weights.

    >>> import numpy as np
    >>> from pynbodyext.calculate.bins.statistics import RMS
    >>> x = np.array([1.0, 3.0])
    >>> w = np.array([1.0, 3.0])
    >>> rms = RMS("rms")
    >>> np.testing.assert_allclose(rms(x, w), np.sqrt(7))
    >>> np.testing.assert_allclose(rms(x, None), np.sqrt(5))
    """

    example_name = "rms"

    def __call__(self, arr: np.ndarray, weight: np.ndarray | None) -> float:
        """Return the root mean square, with NaN for empty bins or zero total weight."""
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
        """Take the square root of each bin's optionally weighted mean of squared values."""
        v = values.astype(float, copy=False)
        with np.errstate(invalid="ignore"):
            return np.sqrt(Mean("mean").vectorized_call(v * v, bins, weights, nbins))

    @classmethod
    def valid(cls, key: str) -> RMS | None:
        """Match the rms token without regard to case."""
        return cls(key) if key.lower() == "rms" else None


class Dispersion(BinStatisticBase):
    """Compute the weighted population standard deviation about the sample mean.

    Parameters
    ----------
    key : str
        Registered terminal token for this reduction, such as "disp", "dispersion"
        or "std".

    Returns
    -------
    float
        Calling the instance with a numerical values array and weights or None
        returns a scalar. An empty input gives NaN.

    See Also
    --------
    RMS : Include the mean when measuring the second moment.

    Notes
    -----
    Compute sqrt(sum(w (x - mean)²)/sum(w)) with unit weights when omitted and no
    sample-size correction. The dispersion of a constant sample is zero. A zero
    total weight gives NaN. Supply finite pairs to the direct reducer.

    Work relative to a sample in each bin so a large offset cannot round
    away the mean of a small spread. A particle with negligible weight
    should not set the velocity origin for the rest of the bin.

    Examples
    --------
    Use a finite sample with explicit nonnegative weights.

    >>> import numpy as np
    >>> from pynbodyext.calculate.bins.statistics import Dispersion
    >>> x = np.array([1.0, 3.0])
    >>> w = np.array([1.0, 3.0])
    >>> disp = Dispersion("disp")
    >>> np.testing.assert_allclose(disp(x, w), np.sqrt(0.75))
    >>> np.testing.assert_allclose(disp(x, None), 1)
    """

    example_name = "disp"

    def __call__(self, arr: np.ndarray, weight: np.ndarray | None) -> float:
        """Compute the optionally weighted population standard deviation about a shifted origin."""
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
        """Compute per-bin population dispersions from centred residuals with optional weights."""
        mean = Mean("mean")
        with np.errstate(invalid="ignore", divide="ignore"):
            residual = values - self._origins(values, bins, weights, nbins)[bins]
            residual -= mean.vectorized_call(residual, bins, weights, nbins)[bins]
            return np.sqrt(mean.vectorized_call(residual * residual, bins, weights, nbins))

    @classmethod
    def valid(cls, key: str) -> Dispersion | None:
        """Recognize disp, dispersion and std as case-insensitive dispersion tokens."""
        return cls(key) if key.lower() in {"disp", "dispersion", "std"} else None


class _DistributionStatistic(BinStatisticBase, abstract=True):
    """A scalar measurement with the same grouped implementation on bins and kernels."""

    def __call__(self, arr: np.ndarray, weight: np.ndarray | None) -> float:
        """Evaluate this distribution statistic by assigning the entire sample to one bin."""
        return float(self.vectorized_call(arr, np.zeros(len(arr), dtype=np.intp), weight, 1)[0])

    def vectorized_call(
        self, values: np.ndarray, bins: np.ndarray, weights: np.ndarray | None, nbins: int
    ) -> np.ndarray:
        """Reduce values by bin index through the shared distribution statistics kernel."""
        return grouped_statistics([self], values, bins, weights, nbins)[0]


class InvertedPercentile(_DistributionStatistic):
    """Smallest observed value reaching the requested percentage of the weight."""

    example_name = "icdf50"

    def __init__(self, key: str, percentile: float) -> None:
        super().__init__(key)
        self.percentile = percentile

    @classmethod
    def valid(cls, key: str) -> InvertedPercentile | None:
        """Parse an icdf token using the same level bounds as a percentile query."""
        if key.lower().startswith("icdf"):
            level = Percentile.valid("p" + key[4:])
            if level is not None:
                return cls(key, level.percentile)
        return None


class Variance(_DistributionStatistic):
    """Population variance, in squared field units."""

    example_name = "variance"

    @classmethod
    def valid(cls, key: str) -> Variance | None:
        """Match the variance token without regard to case."""
        return cls(key) if key.lower() == "variance" else None

    def output_units(self, units: Any, weight_units: Any) -> Any:
        """Square the field units for variance when units are defined."""
        return units if units is None or isinstance(units, NoUnit) else units**2


class Skewness(_DistributionStatistic):
    """Third standardized moment, undefined for zero spread."""

    example_name = "skewness"

    @classmethod
    def valid(cls, key: str) -> Skewness | None:
        """Match the skewness token without regard to case."""
        return cls(key) if key.lower() == "skewness" else None

    def output_units(self, units: Any, weight_units: Any) -> Any:
        """Report dimensionless units for the standardized third moment."""
        return Unit("1")


class _Extremum(_DistributionStatistic, abstract=True):
    def validate_weight(self, weighted: bool) -> None:
        """Reject weights because minimum and maximum operate on the values alone."""
        if weighted:
            raise ValueError(f"{self.key} does not accept a weight.")


class Minimum(_Extremum):
    """Minimum finite sample on the selected support."""

    example_name = "min"

    @classmethod
    def valid(cls, key: str) -> Minimum | None:
        """Recognize minimum and min as case-insensitive lower-extremum tokens."""
        return cls(key) if key.lower() in ("minimum", "min") else None


class Maximum(_Extremum):
    """Maximum finite sample on the selected support."""

    example_name = "max"

    @classmethod
    def valid(cls, key: str) -> Maximum | None:
        """Recognize maximum and max as case-insensitive upper-extremum tokens."""
        return cls(key) if key.lower() in ("maximum", "max") else None


_MOMENTS = (Mean, Dispersion, RMS, Variance, Skewness)
_PERCENTILES = (Percentile, Median, InvertedPercentile)
GROUPED_STATISTICS = (*_MOMENTS, *_PERCENTILES, Minimum, Maximum, Sum)


def _moments(
    wanted: set[type[BinStatisticBase]], x: np.ndarray, group: np.ndarray, weight: np.ndarray | None, size: int
) -> dict[type[BinStatisticBase], np.ndarray]:
    """Compute normalized moments about a heavily weighted sample in each group."""
    w = weight
    peaks = np.ones(size)
    if w is not None:
        peaks.fill(0)
        np.maximum.at(peaks, group, w)
        w = w / peaks[group]
    total = np.bincount(group, weights=w, minlength=size)

    def average(y: np.ndarray) -> np.ndarray:
        sums = np.bincount(group, weights=y if w is None else y * w, minlength=size)
        return np.divide(sums, total, out=np.full(size, np.nan), where=total > 0)

    # Scaling by powers of two preserves small offsets for large finite samples.
    peak = np.zeros(size)
    np.maximum.at(peak, group, np.abs(x))
    exponent = np.frexp(peak)[1]
    scaled = np.ldexp(x, -exponent[group])
    origin = np.full(size, np.inf)
    np.minimum.at(origin, group, scaled if w is None else np.where(w == 1, scaled, np.inf))
    offset = scaled - origin[group]
    center = average(offset)
    out: dict[type[BinStatisticBase], np.ndarray] = {}
    if Mean in wanted:
        out[Mean] = np.ldexp(origin + center, exponent)
    if RMS in wanted:
        out[RMS] = np.ldexp(np.sqrt(average(scaled * scaled)), exponent)
    if wanted.intersection((Dispersion, Variance, Skewness)):
        residual = offset - center[group]
        variance = average(residual * residual)
        std = np.sqrt(variance)
        out[Dispersion] = np.ldexp(std, exponent)
        if Variance in wanted:
            with np.errstate(over="ignore"):
                out[Variance] = np.ldexp(variance, 2 * exponent)
        if Skewness in wanted:
            third = average(residual * residual * residual)
            out[Skewness] = np.divide(third, variance * std, out=np.full(size, np.nan), where=variance > 0)
    return out


def grouped_statistics(
    stats: list[BinStatisticBase], values: np.ndarray, bins: np.ndarray, weights: np.ndarray | None, nbins: int
) -> list[np.ndarray]:
    """Reduce a batch over the same support. SPH weights already include kernel and measure."""
    kinds = {type(s) for s in stats}
    x = np.asarray(values, dtype=float)
    w = None if weights is None else np.asarray(weights, dtype=float)
    if x.shape != bins.shape or (w is not None and w.shape != x.shape):
        raise ValueError("Supply one scalar value and optional weight per sample.")
    results: dict[type[BinStatisticBase], np.ndarray] = {}
    if Sum in kinds:
        results[Sum] = Sum("sum").vectorized_call(x, bins, w, nbins)
    keep = np.isfinite(x)
    if w is not None:
        if kinds != {Sum} and has_negative_weight(w):
            raise ValueError("Weight values must be nonnegative.")
        keep &= (w > 0) & np.isfinite(w)
        w = w[keep]
    x, group = x[keep], bins[keep]
    if kinds.intersection(_MOMENTS):
        results.update(_moments(kinds, x, group, w, nbins))
    for kind, operation, initial in ((Minimum, np.minimum, np.inf), (Maximum, np.maximum, -np.inf)):
        if kind in kinds:
            extreme = np.full(nbins, initial)
            operation.at(extreme, group, x)
            extreme[~np.isfinite(extreme)] = np.nan
            results[kind] = extreme
    levels = [(s.percentile, type(s) is InvertedPercentile) for s in stats if isinstance(s, _PERCENTILES)]
    quantiles = iter(grouped_percentiles(x, group, w, nbins, levels) if levels else [])
    return [next(quantiles) if isinstance(s, _PERCENTILES) else results[type(s)] for s in stats]
