"""Sorted weighted percentiles and histogram refinement for interleaved samples."""

from __future__ import annotations

from math import frexp
from sys import float_info
from typing import TYPE_CHECKING, Any

import numpy as np

from pynbodyext.util._integers import as_integer
from pynbodyext.util.arrays import array_unit_source, has_negative_weight, required_array

if TYPE_CHECKING:
    from collections.abc import Iterator


def _as_float(values: Any) -> np.ndarray:
    return np.asarray(values, dtype=float)


def _pairs(values: Any, weights: Any) -> tuple[np.ndarray, np.ndarray]:
    """Remove pairs together, preserving the original sample addresses and integer masses."""
    x = np.asarray(array_unit_source(values), dtype=float)
    w = np.asarray(array_unit_source(weights))
    if x.shape != w.shape:
        raise ValueError(f"values and weights must have the same shape, got {x.shape} and {w.shape}.")
    if w.dtype.kind not in "iu":
        w = w.astype(float, copy=False)
    if np.ma.isMaskedArray(values) or np.ma.isMaskedArray(weights):
        missing = np.ma.getmaskarray(values) | np.ma.getmaskarray(weights)
        w = np.where(missing, 0, w)
    return x, w


def _flat_samples(values: Any, weights: Any, segments: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Flatten a batch of samples into values, weights and a sample index each.

    Accepts one sample (1-D), one per row (2-D), or flat arrays with a length per
    segment; the caller gets the same three things either way.
    """
    values_array, weights_array = _pairs(values, weights)
    if segments is not None:
        lengths = np.asarray(required_array(segments, "segments"))
        if (
            values_array.ndim != 1
            or lengths.ndim != 1
            or (lengths.size and (lengths.dtype.kind not in "iu" or np.any(lengths < 0)))
        ):
            raise ValueError("Provide flat inputs and nonnegative integer lengths for segments.")
        if sum(map(int, lengths)) != len(values_array):
            raise ValueError("The lengths of the segments must sum to the number of values.")
        sample_of = np.repeat(np.arange(len(lengths)), lengths.astype(np.intp, copy=False))
        return values_array.ravel(), weights_array.ravel(), sample_of, len(lengths)
    if values_array.ndim == 1:
        values_array = values_array[None, :]
        weights_array = weights_array[None, :]
    if values_array.ndim != 2:
        raise ValueError(f"values must be 1-D or 2-D, got shape {values_array.shape}.")
    sample_of = np.repeat(np.arange(len(values_array)), values_array.shape[1])
    return values_array.ravel(), weights_array.ravel(), sample_of, len(values_array)


def _segment_cumsum(weights: np.ndarray, sizes: np.ndarray) -> np.ndarray:
    """Accumulate each nonempty segment from zero in its original order."""
    width = int(sizes.max())
    if sizes.min() == width:
        return np.cumsum(weights.reshape(-1, width), axis=1).ravel()
    # Group similar lengths so that the padded workspace holds fewer than
    # twice the selected entries, even for a single exceptionally long row.
    starts = np.cumsum(sizes) - sizes
    result = np.empty_like(weights)
    while width:
        rows = (sizes > width // 2) & (sizes <= width)
        if rows.any():
            columns = np.arange(width)
            valid = columns < sizes[rows, None]
            indices = (starts[rows, None] + columns)[valid]
            block = np.zeros(valid.shape)
            block[valid] = weights[indices]
            np.cumsum(block, axis=1, out=block)
            result[indices] = block[valid]
        width //= 2
    return result


def weighted_percentiles(
    values: Any, weights: Any, percentile: float, *, segments: Any = None, method: str = "legacy"
) -> np.ndarray | float:
    """Compute a weighted percentile for one sample, rows or consecutive segments.

    Parameters
    ----------
    values : array-like
        One-dimensional samples or a rectangular batch, one sample per row.
    weights : array-like
        Weights in the same shape. Choose one common weight unit.
    percentile : float
        Requested percentage in [0, 100].
    segments : array-like of int, optional
        Lengths of consecutive samples in flat input. Their sum must equal the
        number of values.
    method : {"legacy", "inverted_cdf"}
        Interpolate on the shifted cumulative curve by default or select the
        lowest value reaching the target weight.

    Returns
    -------
    float or ndarray
        One float for an unsegmented 1D input, otherwise one value per row or
        segment. A sample without support gives NaN. The numerical result does not
        carry units.

    See Also
    --------
    bucketed_weighted_percentiles : Use explicit sample IDs for the legacy estimator.

    Notes
    -----
    For sorted values x_i with positive weights w_i, let C_i be the inclusive
    cumulative weight. Legacy interpolation uses coordinates (C_i - w_1)/(C_n -
    w_1) and linearly interpolates x at percentile/100. A single supported point
    returns its own value.

    The inverse CDF uses the first value reaching the requested fraction of the
    full positive weight. A mask on either input excludes the pair before sign
    checks. Both methods discard nonfinite pairs and zero weights.
    The legacy path drops nonpositive weights, while inverted_cdf rejects finite
    negative weights. Equal subdivisions at one value are recombined if
    the parent mass divides back into the same shares. Samples are sorted
    internally.

    Examples
    --------
    Compare the two median conventions and check independent segments.

    >>> import numpy as np
    >>> from pynbodyext.calculate.bins.statistics import weighted_percentiles
    >>> assert weighted_percentiles([1, 3], [1, 3], 50) == 2
    >>> assert weighted_percentiles([1, 3], [1, 3], 50, method="inverted_cdf") == 3
    >>> rows = weighted_percentiles([[1, 2], [3, 4]], [[1, 1], [1, 3]], 50)
    >>> np.testing.assert_allclose(rows, [1.5, 3.5])
    >>> parts = weighted_percentiles([6, 1, 2, 3, 4], [1, 1, 1, 1, 0], 50, segments=[1, 3, 1])
    >>> np.testing.assert_allclose(parts, [6, 2, np.nan])
    """
    single = segments is None and np.asarray(values).ndim == 1
    values_array, weights_array, sample_of, n_samples = _flat_samples(values, weights, segments)

    if method not in ("legacy", "inverted_cdf"):
        raise ValueError("Choose method='legacy' or 'inverted_cdf'.")
    if method == "inverted_cdf" and has_negative_weight(weights_array):
        raise ValueError("Weight values must be nonnegative.")
    if not 0 <= percentile <= 100:
        raise ValueError("Expected a finite percentile in [0, 100].")
    carry = (weights_array > 0.0) & np.isfinite(weights_array) & np.isfinite(values_array)
    (out,) = grouped_percentiles(
        values_array[carry], sample_of[carry], weights_array[carry], n_samples, [(percentile, method == "inverted_cdf")]
    )
    return float(out[0]) if single else out


def _rejoin_splits(x: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Reconstruct an atom split into equal floating shares at one coordinate."""
    tied = x[:-1] == x[1:]
    if not tied.any():
        return weights
    result = weights.copy()
    changes = np.flatnonzero(np.diff(tied, prepend=False, append=False))
    for first, last in changes.reshape(-1, 2):
        shares = result[first : last + 1]
        piece = float(shares[0])
        mass = piece * len(shares)
        if mass / len(shares) == piece and np.all(shares == piece):
            # Preserve the indexing into x. No other coordinate or unequal
            # tail at this coordinate contributes to the rounded parent.
            shares[0] = mass
            shares[1:] = 0
    return result


def _exact_index(x: np.ndarray, weights: np.ndarray, q: float) -> int:
    """Compare integer multiples of one binary unit, even across the full float range."""
    numerator, denominator = float(q).as_integer_ratio()
    if np.all(weights == weights[0]):
        return (len(weights) * numerator - 1) // (100 * denominator)

    mass = weights if weights.dtype.kind in "iu" else _rejoin_splits(x, weights)

    # Every positive binary64 in the group is an integer multiple of the
    # spacing at the smallest weight. Never round a partial sum or rescale a
    # tiny tail to zero. Two passes avoid storing an array of Python integers.
    def counts() -> Iterator[int]:
        if weights.dtype.kind in "iu":
            yield from map(int, weights)
            return
        shift = max(0, float_info.mant_dig - frexp(float(weights.min()))[1])
        for weight in mass:
            n, d = float(weight).as_integer_ratio()
            yield n << (shift - (d.bit_length() - 1))

    target = numerator * sum(counts())
    cumulative = 0
    for index, count in enumerate(counts()):
        cumulative += count
        if cumulative * (100 * denominator) >= target:
            return index
    raise AssertionError("A positive sample must reach its target weight.")


def _curve(w: np.ndarray, lengths: np.ndarray, starts: np.ndarray, ends: np.ndarray, inverse: bool) -> np.ndarray:
    """Normalize a cumulative sum independently for every occupied group."""
    mass = w.astype(float, copy=True)
    if not inverse:
        # Starting at zero avoids subtracting a large first weight afterwards.
        mass[starts] = 0.0
    with np.errstate(over="ignore"):
        cumulative = _segment_cumsum(mass, lengths)
    if not np.isfinite(cumulative).all():
        exponents = np.frexp(np.maximum.reduceat(mass, starts))[1]
        cumulative = _segment_cumsum(np.ldexp(mass, -np.repeat(exponents, lengths)), lengths)
    total = np.repeat(cumulative[ends], lengths)
    return np.divide(cumulative, total, out=np.zeros_like(total), where=total > 0)


def _resolve_jumps(
    x: np.ndarray,
    w: np.ndarray,
    unweighted: bool,
    level: float,
    lengths: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    curve: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
) -> None:
    """Refine ambiguous brackets using the original weights and percentage."""
    target = level / 100
    tolerance = np.finfo(float).eps * (lengths + 2)
    near = (np.abs(curve[lo] - target) <= tolerance) | (np.abs(curve[hi] - target) <= tolerance)
    ambiguous = np.flatnonzero(near & (lengths > 1))
    if unweighted:
        numerator, denominator = float(level).as_integer_ratio()
        for i in ambiguous:
            hi[i] = starts[i] + (int(lengths[i]) * numerator - 1) // (100 * denominator)
    else:
        for i in ambiguous:
            group = slice(starts[i], ends[i] + 1)
            hi[i] = starts[i] + _exact_index(x[group], w[group], level)


def grouped_percentiles(
    values: np.ndarray, group: np.ndarray, weights: np.ndarray | None, size: int, levels: list[tuple[float, bool]]
) -> list[np.ndarray]:
    """Order finite positive support once. Each level selects interpolation or CDF inversion."""
    if not len(values):
        return [np.full(size, np.nan) for _ in levels]
    order = np.lexsort((values, group))
    x = values[order]
    counts = np.bincount(group, minlength=size)
    used = counts > 0
    lengths = counts[used]
    ends = np.cumsum(lengths) - 1
    starts = ends + 1 - lengths
    w = np.ones(len(x)) if weights is None else weights[order]
    positions = np.arange(len(x))
    results: dict[tuple[float, bool], np.ndarray] = {}
    curves: dict[bool, np.ndarray] = {}
    for level, inverse in levels:
        if (level, inverse) in results:
            continue
        out = np.full(size, np.nan)
        results[level, inverse] = out
        if level in (0, 100):
            out[used] = x[starts if level == 0 else ends]
            continue
        if inverse not in curves:
            curves[inverse] = _curve(w, lengths, starts, ends, inverse)
        curve = curves[inverse]
        target = level / 100.0
        hi = np.minimum(np.minimum.reduceat(np.where(curve >= target, positions, len(x)), starts), ends)
        lo = np.maximum(hi - 1, starts)
        if inverse:
            # A jump may move by a few ulps after rounding either sum.
            # Resolve close calls with the original weights, never a widened threshold.
            _resolve_jumps(x, w, weights is None, level, lengths, starts, ends, curve, lo, hi)
            out[used] = x[hi]
        else:
            # Unweighted interpolation follows NumPy's fractional rank.
            if weights is None:
                rank = target * (lengths - 1)
                lo = starts + rank.astype(np.intp)
                hi = np.minimum(lo + 1, ends)
                t = rank - np.floor(rank)
            else:
                step = curve[hi] - curve[lo]
                t = np.divide(target - curve[lo], step, out=np.zeros_like(step), where=step > 0)
            a, b = x[lo], x[hi]
            with np.errstate(over="ignore", invalid="ignore"):
                delta = b - a
                interpolated = a + t * delta
                if weights is None:
                    interpolated = np.where(t >= 0.5, b - (1 - t) * delta, interpolated)
                out[used] = np.where(np.isfinite(delta), interpolated, (1 - t) * a + t * b)
    return [results[key] for key in levels]


def _lightest_weight(
    sample: np.ndarray, value: np.ndarray, weight: np.ndarray, which: np.ndarray, first_bin: np.ndarray, samples: int
) -> np.ndarray:
    """Weight of each sample's smallest value, which the definition excludes.

    Only the first occupied bin can hold it, so only that bin is ordered.
    """
    in_first = np.flatnonzero(which == first_bin[sample])
    in_first = in_first[np.lexsort((value[in_first], sample[in_first]))]
    heads = np.unique(sample[in_first], return_index=True)[1]
    lightest = np.full(samples, np.nan)
    lightest[sample[in_first[heads]]] = weight[in_first[heads]]
    return lightest


def _bracket(
    sample: np.ndarray, which: np.ndarray, cumulative: np.ndarray, occupied: np.ndarray, crossing: np.ndarray, bins: int
) -> tuple[np.ndarray, np.ndarray]:
    """Weight below the bracketing bins, and the entries that bracket the crossing.

    The value just below the crossing is the largest one in the highest *occupied*
    bin under it — not simply "the bin below", since a lumpy distribution can leave
    several bins empty between the two values a percentile falls between.
    """
    positions = np.arange(bins)[None, :]
    occupied_below = np.where(occupied & (positions < crossing[:, None]), positions, -1)
    below_bin = occupied_below.max(axis=1)
    has_below = below_bin >= 0
    rows = np.arange(len(cumulative))
    base = np.where(has_below, np.where(below_bin > 0, cumulative[rows, np.maximum(below_bin - 1, 0)], 0.0), 0.0)
    picked = which == crossing[sample]
    picked |= has_below[sample] & (which == below_bin[sample])
    return base, picked


def _sample_ids(sample_of: Any, samples: int, values_array: np.ndarray, weights_array: np.ndarray) -> np.ndarray:
    sample_all = np.asarray(required_array(sample_of, "sample_of"))
    if values_array.shape != weights_array.shape or values_array.shape != sample_all.shape:
        raise ValueError(
            "values, weights and sample_of must have the same shape, got "
            f"{values_array.shape}, {weights_array.shape} and {sample_all.shape}."
        )
    if sample_all.ndim != 1 or (
        sample_all.size
        and (sample_all.dtype.kind not in "iu" or np.any(sample_all < 0) or np.any(sample_all >= samples))
    ):
        raise ValueError("Provide flat integer sample_of IDs in [0, samples).")
    return sample_all.astype(np.intp, copy=False)


def bucketed_weighted_percentiles(
    values: Any, weights: Any, percentile: float, *, sample_of: Any, samples: int, bins: int = 1024
) -> np.ndarray:
    """Compute legacy weighted percentiles for interleaved samples by refining value bins.

    Parameters
    ----------
    values : array-like
        Flat sample values in any order.
    weights : array-like
        Flat per-entry weights matching values.
    percentile : float
        Requested percentage in [0, 100].
    sample_of : array-like of int
        Zero-based sample ID for every value, in [0, samples).
    samples : int
        Number of output samples, including empty ones.
    bins : int, default 1024
        Positive count of value buckets for each sample.

    Returns
    -------
    ndarray
        One numerical percentile per sample in sample ID order. NaN marks samples
        without finite positive support.

    See Also
    --------
    weighted_percentiles : Use sorted rows or segments and choose the estimator.

    Notes
    -----
    For sorted values x_i with positive weights w_i, let C_i be the inclusive
    cumulative weight. Legacy interpolation uses coordinates (C_i - w_1)/(C_n -
    w_1) and linearly interpolates x at percentile/100. A single supported point
    returns its own value.

    Accumulate a histogram over unmasked finite pairs with positive weights.
    Refine the target interval using individual values and adjacent support
    instead of taking a bucket centre. Histogram memory scales with samples times
    bins. Endpoints and very unequal weight scales can trigger a full sorted
    calculation.

    Examples
    --------
    The first sample contains 1 and 3, the second contains 8 and the last is
    empty.

    >>> import numpy as np
    >>> from pynbodyext.calculate.bins.statistics import bucketed_weighted_percentiles
    >>> out = bucketed_weighted_percentiles([3, 8, 1], [3, 2, 1], 50, sample_of=[0, 1, 0], samples=3)
    >>> np.testing.assert_allclose(out, [2, 8, np.nan])
    """
    values_array, weights_array = _pairs(values, weights)
    samples = as_integer(samples, "samples", 0)
    bins = as_integer(bins, "bins")
    if not 0 <= percentile <= 100:
        raise ValueError("Expected a finite percentile in [0, 100].")
    sample_all = _sample_ids(sample_of, samples, values_array, weights_array)
    out = np.full(samples, np.nan)

    carries = (weights_array > 0.0) & np.isfinite(weights_array) & np.isfinite(values_array)
    sample = sample_all[carries]
    value = values_array[carries]
    weight = weights_array[carries].astype(float, copy=False)
    if not len(sample):
        return out

    # Endpoints and widely separated scales need the exact sorted curve.
    # The histogram adds back the first weight to locate the target.
    low, high = float(value.min()), float(value.max())
    minimum, maximum = float(weight.min()), float(weight.max())
    if (
        percentile in (0, 100)
        or not np.isfinite(high - low)
        or minimum < np.finfo(float).tiny
        or minimum <= maximum * 1e-6
        or maximum > np.finfo(float).max / len(weight)
    ):
        return grouped_percentiles(value, sample, weight, samples, [(percentile, False)])[0]
    if high <= low:  # every value is the same: no distribution to invert
        out[np.unique(sample)] = low
        return out

    which = np.clip(((value - low) / (high - low) * bins).astype(np.intp), 0, bins - 1)
    histogram = np.bincount(sample * bins + which, weights=weight, minlength=samples * bins).reshape(samples, bins)
    cumulative = np.cumsum(histogram, axis=1)
    total = cumulative[:, -1]
    occupied = histogram > 0
    lightest = _lightest_weight(sample, value, weight, which, np.argmax(occupied, axis=1), samples)

    target = float(percentile) / 100.0
    threshold = lightest + target * (total - lightest)
    crossing = np.clip((cumulative < threshold[:, None]).sum(axis=1), 0, bins - 1)
    base, picked = _bracket(sample, which, cumulative, occupied, crossing, bins)
    selected = np.flatnonzero(picked)
    selected = selected[np.lexsort((value[selected], sample[selected]))]
    starts = np.searchsorted(sample[selected], np.arange(samples))
    stops = np.searchsorted(sample[selected], np.arange(samples), side="right")

    for index in range(samples):
        if not np.isfinite(threshold[index]):
            continue
        block = selected[starts[index] : stops[index]]
        if not len(block):
            continue
        running = base[index] + np.cumsum(weight[block])
        reached = np.flatnonzero(running >= threshold[index])
        at = int(reached[0]) if len(reached) else len(block) - 1
        if at == 0:
            out[index] = value[block[0]]
            continue
        previous_value, next_value = value[block[at - 1]], value[block[at]]
        below, above = running[at - 1], running[at]
        out[index] = (
            next_value
            if above <= below
            else previous_value + (threshold[index] - below) / (above - below) * (next_value - previous_value)
        )
    return out
