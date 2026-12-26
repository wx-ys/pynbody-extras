"""Reduce ordinary scalar projections on an existing batch of ordered ray segments."""

from collections.abc import Mapping, Sequence  # noqa: TC003 - runtime annotations

import numpy as np

from . import transfer
from ._distribution import distribution

_Spec = tuple[str, str, str, str | None]
_Column = tuple[str, np.ndarray, np.ndarray | None]


def _vector(values: np.ndarray) -> np.ndarray:
    """Retain native floating-point views, including noncontiguous field components."""
    a = np.asarray(values)
    if a.ndim != 1 or a.dtype.kind not in "iuf":
        raise ValueError("Supply a one-dimensional real vector.")
    if a.dtype in (np.float32, np.float64) and a.flags.aligned:
        return a
    return np.require(a, dtype=float, requirements="A")


def _support(finite: np.ndarray, weight: np.ndarray | None, lengths: np.ndarray, cartesian: bool) -> np.ndarray:
    """Effective path weights for finite measurements."""
    path = np.where(finite, lengths, 0.0)
    if weight is not None:
        path *= np.where(np.isfinite(weight) & (weight > 0), weight, 0.0)
        if cartesian:
            path[~np.isfinite(path)] = 0
    return path


def _relative_paths(
    span: np.ndarray, first: np.ndarray, last: np.ndarray, offsets: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Form endpoint weights for normalized statistics without overflowing a chord."""
    with np.errstate(over="ignore", under="ignore"):
        left = span * first
        right = left if first is last else span * last
    unsafe = ~np.isfinite(left) | ((left < np.finfo(float).tiny) & (span > 0) & (first > 0))
    if first is not last:
        unsafe |= ~np.isfinite(right) | ((right < np.finfo(float).tiny) & (span > 0) & (last > 0))
    if not unsafe.any():
        return left, right

    # Scale the products once per nonempty ray. Separate mantissas allow
    # both factors to be extreme, including rays with unrelated scales.
    counts = np.diff(offsets)
    starts = offsets[:-1][counts > 0]
    rescale = np.logical_or.reduceat(unsafe, starts)
    # A common chord length cancels exactly. Dividing it out before
    # multiplication avoids rounding subnormal weights to arbitrary multiples.
    shortest = np.minimum.reduceat(np.where(span > 0, span, np.inf), starts)
    uniform = rescale & (shortest == np.maximum.reduceat(span, starts))
    span = np.where(np.repeat(uniform, counts[counts > 0]) & (span > 0), 1.0, span)
    fraction, exponent = np.frexp(span)
    peak = np.maximum(first, last)
    mantissa, peak_exponent = np.frexp(peak)
    # The product mantissa can fall below 0.5. Normalize it before
    # choosing the shift so no usable bit is lost at the small end.
    product_exponent = exponent + peak_exponent + np.frexp(fraction * mantissa)[1]
    power = np.where((span > 0) & (peak > 0), product_exponent, -3000)
    # Keep the largest product near the top of the float range. Scaling
    # to unity can erase a tiny tail with a measurable square root.
    peak_power = np.maximum.reduceat(power, starts)
    correction = np.where(rescale, np.finfo(float).maxexp - peak_power, 0)
    shift = exponent + np.repeat(correction, counts[counts > 0])

    def scaled(w: np.ndarray) -> np.ndarray:
        mantissa, exp = np.frexp(w)
        with np.errstate(under="ignore"):
            result = np.ldexp(fraction * mantissa, exp + shift)
        # Preserve the limits of positive support, including either tail.
        result[(span > 0) & (w > 0) & (result == 0)] = np.finfo(float).smallest_subnormal
        return result

    left = scaled(first)
    return left, left if first is last else scaled(last)


def _normalized_path(
    values: np.ndarray, weight: np.ndarray | None, lengths: np.ndarray, offsets: np.ndarray
) -> np.ndarray:
    """Piecewise constant valid paths, up to one scale factor per ray."""
    path = np.where(np.isfinite(values), lengths, 0.0)
    if weight is not None:
        w = np.where(np.isfinite(weight) & (weight > 0), weight, 0.0)
        path, _ = _relative_paths(path, w, w, offsets)
    return path


def _terms(column: _Column, lengths: np.ndarray, cartesian: bool) -> tuple[np.ndarray, np.ndarray]:
    """Compute the numerator samples and their own valid path measures."""
    _, x, weight = column
    finite = np.isfinite(x)
    path = _support(finite, weight, lengths, cartesian)
    return path * np.where(finite, x, 0.0), path


def _reference_ray(column: _Column, lengths: np.ndarray, distance: float, cartesian: bool) -> float:
    """Replay a cancelling or overflowing sum using the original projection's NumPy order."""
    mode, x, weight = column
    if mode == "coverage":
        fraction = lengths[np.isfinite(x)].sum() / distance
        return float(fraction if cartesian else np.clip(fraction, 0, 1))
    if cartesian:
        finite = np.isfinite(x)
        values, path = x[finite].astype(float, copy=False), lengths[finite]
        if mode == "integral":
            return float(path @ values) if values.size else np.nan
        if weight is not None:
            path *= weight[finite]
        valid = (path > 0) & np.isfinite(path)
        return float(np.average(values[valid], weights=path[valid])) if valid.any() else np.nan
    num, path = _terms(column, lengths, cartesian)
    total = np.add.reduceat(path, [0])[0]
    if not total > 0:
        return np.nan
    integral = np.add.reduceat(num, [0])[0]
    return float(integral if mode == "integral" else integral / total)


def _validate_segments(lengths: np.ndarray, offsets: np.ndarray, distances: np.ndarray) -> None:
    if (
        len(offsets) != len(distances) + 1
        or offsets[0] != 0
        or offsets[-1] != len(lengths)
        or np.any(offsets[1:] < offsets[:-1])
        or not all(np.all(np.isfinite(a) & (a > 0)) for a in (lengths, distances))
    ):
        raise ValueError("Supply valid segment offsets and positive finite ray and segment lengths.")


def _numpy_batch(
    columns: tuple[_Column, ...], lengths: np.ndarray, offsets: np.ndarray, distances: np.ndarray, cartesian: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Group adjacent samples independently for every nonempty ray."""
    _validate_segments(lengths, offsets, distances)
    output = np.full((len(columns), len(distances)), np.nan)
    replay = np.zeros_like(output, dtype=bool)
    active = offsets[1:] > offsets[:-1]
    indices = offsets[:-1][active]
    for i, column in enumerate(columns):
        mode, values, weight = column
        if mode not in ("mean", "coverage", "integral") or (weight is not None and mode != "mean"):
            raise ValueError("Only means accept a weight. Choose integral, coverage or mean.")
        if mode == "coverage":
            output[i].fill(0.0)
            path = np.where(np.isfinite(values), lengths, 0.0)
            fraction = np.add.reduceat(path, indices) / distances[active]
            output[i, active] = fraction if cartesian else np.clip(fraction, 0.0, 1.0)
            continue
        terms, path = _terms(column, lengths, cartesian)
        total = np.add.reduceat(path, indices)
        integral = np.add.reduceat(terms, indices)
        if cartesian:
            magnitude = np.add.reduceat(np.abs(terms), indices)
            replay[i, active] = (np.abs(integral) < 1e-3 * magnitude) | ~np.isfinite(integral) | ~np.isfinite(total)
        if mode == "mean":
            np.divide(integral, total, out=integral, where=total > 0)
        output[i, active] = np.where(total > 0, integral, np.nan)
    return output, replay


def _dispersion(x: np.ndarray, path: np.ndarray, starts: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Center on a well-supported sample before computing each ray's central moment."""
    peak = np.maximum.reduceat(path, starts)
    supported = peak > 0
    anchor = np.minimum.reduceat(np.where(path == np.repeat(peak, counts), np.arange(len(x)), len(x)), starts)
    # Leave room for differences of opposite signs, even at the limit of float64.
    wide = np.maximum.reduceat(np.where(path > 0, np.abs(x), 0.0), starts) > np.finfo(float).max / 4
    if wide.any():
        x = x * np.repeat(np.where(wide, 0.25, 1.0), counts)
    delta = np.zeros_like(path)
    np.subtract(x, np.repeat(x[anchor], counts), out=delta, where=path > 0, dtype=float)
    # Normalize square roots so a tiny weight can still contribute a finite
    # dispersion when its associated field value is very large.
    root = np.sqrt(path) / np.repeat(np.sqrt(np.where(supported, peak, 1.0)), counts)
    total = np.add.reduceat(root * root, starts)
    root /= np.repeat(np.sqrt(np.where(supported, total, 1.0)), counts)
    delta -= np.repeat(np.add.reduceat(delta * root * root, starts), counts)
    sigma = np.hypot.reduceat(delta * root, starts)
    sigma[wide] *= 4
    return np.where(supported, sigma, np.nan)


def _extrema(
    mode: str,
    x: np.ndarray,
    starts: np.ndarray,
    counts: np.ndarray,
    lengths: np.ndarray,
    entry: np.ndarray | None,
    peak_fraction: np.ndarray | None = None,
) -> np.ndarray:
    """Resolve ties by traversal order and accumulate depth independently per ray."""
    if mode == "minimum":
        result = np.minimum.reduceat(np.where(np.isfinite(x), x, np.inf), starts)
    else:
        values = np.where(np.isfinite(x), x, -np.inf)
        result = np.maximum.reduceat(values, starts)
        if mode == "peak_depth":
            matched = values == np.repeat(result, counts)
            peak = np.minimum.reduceat(np.where(matched, np.arange(len(x)), len(x)), starts)
            # Each pair splits the ray at the leading edge of its peak segment.
            prefix = np.add.reduceat(lengths, np.column_stack((starts, peak)).ravel())[::2]
            fraction = 0.5 if peak_fraction is None else peak_fraction[peak]
            depth = np.where(peak == starts, 0.0, prefix) + fraction * lengths[peak]
            if entry is not None:
                depth += entry
            return np.where(np.isfinite(result), depth, np.nan)
    return np.where(np.isfinite(result), result, np.nan)


def _statistics(
    fields: Mapping[str, np.ndarray],
    specs: Sequence[_Spec],
    lengths: np.ndarray,
    offsets: np.ndarray,
    distances: np.ndarray,
    cartesian: bool,
    entry_depths: np.ndarray | None,
) -> np.ndarray:
    """Reduce the extra statistics on the same ordered samples as the standard maps."""
    _validate_segments(lengths, offsets, distances)
    counts = np.diff(offsets)
    active = counts > 0
    starts, counts = offsets[:-1][active], counts[active]
    entry = None
    if entry_depths is not None:
        if entry_depths.shape != distances.shape:
            raise ValueError("Supply one entry depth per ray.")
        entry = entry_depths[active]
    output = np.full((len(specs), len(distances)), np.nan)
    dispersions = {}
    for i, (_, mode, field, weight_field) in enumerate(specs):
        x = fields[field]
        weight = None if weight_field is None else fields[weight_field]
        if mode in ("minimum", "maximum", "peak_depth") and weight is None:
            output[i, active] = _extrema(mode, x, starts, counts, lengths, entry)
        elif mode == "weight_integral":
            output[i].fill(0.0)
            with np.errstate(over="ignore"):
                path = _support(np.isfinite(x), weight, lengths, False)
                output[i, active] = np.add.reduceat(path, starts)
            if not np.isfinite(output[i]).all():
                raise OverflowError("Weight integral exceeds floating-point range. Please rescale the weights.")
        elif mode in ("std", "variance"):
            key = field, weight_field
            if key not in dispersions:
                path = _support(np.isfinite(x), weight, lengths, cartesian)
                dispersions[key] = _dispersion(x, path, starts, counts)
            sigma = dispersions[key]
            output[i, active] = sigma if mode == "std" else sigma**2
        else:
            raise ValueError(f"Invalid projection statistic or weight for {mode!r}.")
    return output


def reduce_projections(
    samples: Mapping[str, np.ndarray],
    specs: Sequence[_Spec],
    lengths: np.ndarray,
    offsets: np.ndarray,
    distances: np.ndarray,
    *,
    cartesian: bool,
    entry_depths: np.ndarray | None = None,
) -> np.ndarray:
    """Return one row per map and one column per ray. Clipped rays may start after the near endpoint."""
    if not specs:
        return np.empty((0, len(distances)))
    if np.asarray(offsets).dtype.kind not in "iu":
        raise ValueError("Expected integer offsets.")
    names = {key for _, _, field, weight in specs for key in (field, weight) if key is not None}
    fields = {key: _vector(samples[key]) for key in names}
    lengths = np.require(lengths, dtype=float, requirements="A")
    distances = np.require(distances, dtype=float, requirements="A")
    offsets = np.require(offsets, dtype=np.intp, requirements="A")
    if any(a.ndim != 1 for a in (lengths, offsets, distances)) or any(
        a.shape != lengths.shape for a in fields.values()
    ):
        raise ValueError("Expected matching one-dimensional sample and segment vectors.")
    basic, extra = [], []
    columns: list[_Column] = []
    for i, (_, mode, field, weight) in enumerate(specs):
        if mode in ("mean", "integral", "coverage"):
            basic.append(i)
            columns.append((mode, fields[field], None if weight is None else fields[weight]))
        else:
            extra.append(i)
    if not extra:
        return _moments(tuple(columns), lengths, offsets, distances, cartesian)
    values = _statistics(fields, [specs[i] for i in extra], lengths, offsets, distances, cartesian, entry_depths)
    if not basic:
        return values
    result = np.empty((len(specs), len(distances)))
    result[basic] = _moments(tuple(columns), lengths, offsets, distances, cartesian)
    result[extra] = values
    return result


def _moments(
    columns: tuple[_Column, ...], lengths: np.ndarray, offsets: np.ndarray, distances: np.ndarray, cartesian: bool
) -> np.ndarray:
    """Keep the original native and reference paths for integrals, means and coverage."""
    # A finite mean can survive an overflowing numerator or a product
    # smaller than the least subnormal. Keep three factors and a reduction
    # of up to intp.max entries within range on the ordinary fused path.
    def extreme(values: np.ndarray) -> bool:
        if values.dtype == np.float32:
            return False
        magnitude = np.abs(values)
        return bool(np.any(np.isfinite(values) & ((magnitude > 1e90) | ((magnitude > 0) & (magnitude < 1e-90)))))

    wide_lengths = any(mode == "mean" for mode, _, _ in columns) and extreme(lengths)
    normalized = [
        i for i, (mode, values, weight) in enumerate(columns)
        if mode == "mean" and (wide_lengths or extreme(values) or (weight is not None and extreme(weight)))
    ]
    if normalized:
        _validate_segments(lengths, offsets, distances)
        result = np.empty((len(columns), len(distances)))
        ordinary = [i for i in range(len(columns)) if i not in normalized]
        if ordinary:
            result[ordinary] = _moments(tuple(columns[i] for i in ordinary), lengths, offsets, distances, cartesian)
        for i in normalized:
            _, values, weight = columns[i]
            path = _normalized_path(values, weight, lengths, offsets)
            result[i] = distribution((values, values, path, path, offsets), ["mean"])["mean"]
        return result
    kernel = transfer._volume_kernel("observation_moments")
    reduce = _numpy_batch if kernel is None else kernel
    output, replay = reduce(columns, lengths, offsets, distances, cartesian)
    for i, r in zip(*np.nonzero(replay), strict=True):
        mode, values, weights = columns[i]
        row = slice(offsets[r], offsets[r + 1])
        part = (mode, values[row], None if weights is None else weights[row])
        output[i, r] = _reference_ray(part, lengths[row], distances[r], cartesian)
    return output
