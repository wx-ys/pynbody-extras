"""Positive path distributions for constant and piecewise affine sightlines."""

from collections.abc import Callable, Sequence
from fractions import Fraction
from math import fsum

import numpy as np

from . import transfer

_Pieces = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]


def _locate(
    q: float, total: float, size: int, cumulative: Callable[[int], float], tail: Callable[[int], float]
) -> tuple[int, float | None]:
    """Locate a jump, or return the mass left from the preceding knot."""
    target = q * total
    left, right = 0, size
    remaining, exact = 0.0, False
    while left < right:
        i = (left + right) // 2
        below = cumulative(i)
        diff = target - 100 * below
        if abs(diff) <= 4 * np.finfo(float).eps * target:
            # The total itself can round. Accumulate the mass on each side
            # separately and compare products exactly in the ambiguous case.
            low, high = Fraction(float(below)), Fraction(float(tail(i)))
            diff = float(Fraction(float(q)) * (low + high) - 100 * low)
        if diff > 0:
            left, remaining = i + 1, diff / 100
        else:
            right, exact = i, diff == 0
    return min(right, size - 1), None if exact or right in (0, size) else remaining


def _atoms(lo: np.ndarray, mass: np.ndarray, levels: np.ndarray) -> np.ndarray:
    order = np.argsort(lo)
    values, weights = lo[order], mass[order]
    # Compensated prefixes keep exact jumps when a chord is subdivided.
    sums = np.empty_like(weights)
    running = correction = 0.0
    for i, val in enumerate(weights):
        nxt = running + val
        correction += (running - nxt) + val if running >= val else (val - nxt) + running
        running = nxt
        sums[i] = running + correction

    def tail(i: int) -> float:
        return fsum(weights[i + 1 :])

    return np.array(
        [values[-1 if q == 100 else _locate(q, sums[-1], len(values), sums.__getitem__, tail)[0]] for q in levels]
    )


def _inside_interval(
    lower: float, upper: float, remaining: float, lo: np.ndarray, hi: np.ndarray, a: np.ndarray, b: np.ndarray
) -> float:
    """Invert the quadratic cumulative mass between two consecutive field values."""
    active = (lo <= lower) & (hi >= upper)
    left, right = lo[active], hi[active]
    scale = np.where(np.maximum(abs(left), abs(right)) > np.finfo(float).max / 2, 0.5, 1.0)
    width = right * scale - left * scale

    def density(bound: float) -> float:
        t = (bound * scale - left * scale) / width
        fraction = (upper * scale - lower * scale) / width
        return fsum(fraction * ((1 - t) * a[active] + t * b[active]))

    first, last = density(lower), density(upper)
    total = first + last
    if remaining >= total:
        return upper
    if remaining <= 0.0:
        return lower
    fraction = remaining / total
    if fraction == 0:
        return lower
    first, last = first / total, last / total
    t = min(1.0, fraction / (first + np.hypot(first * np.sqrt(1 - fraction), last * np.sqrt(fraction))))
    if lower < 0 < upper:
        return (1 - t) * lower + t * upper
    return lower + t * (upper - lower) if t <= 0.5 else upper - (1 - t) * (upper - lower)


def _cdf_inverse(x: np.ndarray, y: np.ndarray, a: np.ndarray, b: np.ndarray, levels: np.ndarray) -> np.ndarray:
    """Reference inverse with explicitly integrated slopes and point masses."""
    valid = (
        np.isfinite(x) & np.isfinite(y) & np.isfinite(a) & np.isfinite(b) & (a >= 0) & (b >= 0) & ((a > 0) | (b > 0))
    )
    if not valid.any():
        return np.full(len(levels), np.nan)
    x, y, a, b = (z[valid].astype(float, copy=False) for z in (x, y, a, b))
    shift = 1 - int(np.frexp(max(a.max(), b.max()))[1])
    a, b = np.ldexp(a, shift), np.ldexp(b, shift)
    descending = x > y
    lo, hi = np.minimum(x, y), np.maximum(x, y)
    a, b = np.where(descending, b, a), np.where(descending, a, b)
    mass = a + b
    if np.array_equal(lo, hi):
        return _atoms(lo, mass, levels)
    total = fsum(mass)
    knots = np.unique(np.concatenate([lo, hi]))
    out = np.empty(len(levels))
    cache: dict[int, tuple[float, float]] = {}

    def masses(index: int) -> tuple[float, float]:
        if index in cache:
            return cache[index]
        value = knots[index]
        m = (lo < value) & (hi > value)
        # Halving protects differences between opposite float limits.
        left, right = lo[m], hi[m]
        scale = np.where(np.maximum(abs(left), abs(right)) > np.finfo(float).max / 2, 0.5, 1.0)
        t = (value * scale - left * scale) / (right * scale - left * scale)
        cache[index] = (
            fsum(np.concatenate((mass[hi <= value], t * ((2 - t) * a[m] + t * b[m])))),
            fsum(np.concatenate((mass[(lo >= value) & (hi > value)], (1 - t) * ((1 - t) * a[m] + (1 + t) * b[m])))),
        )
        return cache[index]

    for i, q in enumerate(levels):
        if q in (0, 100):
            out[i] = knots[0 if q == 0 else -1]
            continue
        end, remaining = _locate(q, total, len(knots), lambda j: masses(j)[0], lambda j: masses(j)[1])
        if remaining is None:
            out[i] = knots[end]
            continue
        out[i] = _inside_interval(knots[end - 1], knots[end], remaining, lo, hi, a, b)
    return out


def _percentiles(pieces: _Pieces, levels: np.ndarray) -> np.ndarray:
    x, y, a, b, offsets = pieces
    kernel = transfer._volume_kernel("ray_percentiles")
    if kernel is not None:
        return kernel(x, y, a, b, offsets, levels)
    result = np.empty((len(levels), len(offsets) - 1))
    for i, (start, stop) in enumerate(zip(offsets[:-1], offsets[1:], strict=True)):
        result[:, i] = _cdf_inverse(x[start:stop], y[start:stop], a[start:stop], b[start:stop], levels)
    return result


def _quadrature(pieces: _Pieces) -> tuple[np.ndarray, np.ndarray, int]:
    """Three Gauss points integrate degree four including the linear weight."""
    x, y, a, b, _ = pieces
    if x is y:
        return x, a, 1
    nodes = np.array([-0.5 * np.sqrt(0.6), 0.0, 0.5 * np.sqrt(0.6)]) + 0.5
    values = np.where((x == y)[:, None], x[:, None], (1 - nodes) * x[:, None] + nodes * y[:, None])
    path = ((1 - nodes) * a[:, None] + nodes * b[:, None]) * (np.array([5.0, 8.0, 5.0]) / 18)
    return values.ravel(), path.ravel(), 3


def _shape(pieces: _Pieces, modes: set[str], origin: np.ndarray | None) -> dict[str, np.ndarray]:
    """Share positive path weights and centered moments for a batch of statistics."""
    offsets = pieces[-1]
    result = {mode: np.full(len(offsets) - 1, np.nan) for mode in modes}
    counts = np.diff(offsets)
    active = counts > 0
    if not active.any():
        return result
    values, path, multiplicity = _quadrature(pieces)
    starts, counts = offsets[:-1][active] * multiplicity, counts[active] * multiplicity
    good = np.isfinite(values) & np.isfinite(path) & (path > 0)
    path = np.where(good, path, 0.0)
    values = np.where(good, values, 0.0).astype(float, copy=False)
    peak = np.maximum.reduceat(path, starts)
    supported = peak > 0
    root = np.sqrt(path) / np.repeat(np.sqrt(np.where(supported, peak, 1.0)), counts)
    norm = np.add.reduceat(root * root, starts)
    root /= np.repeat(np.sqrt(np.where(supported, norm, 1.0)), counts)
    if "rms" in modes:
        raw = values if origin is None else values + np.repeat(origin[active], counts)
        rms = np.hypot.reduceat(raw * root, starts)
        result["rms"][active] = np.where(supported, rms, np.nan)
    if modes - {"rms"}:
        # Translate before computing moments. Exclude unsupported samples from
        # the origin and scale so outliers of zero mass cannot bias the result.
        anchor = np.minimum.reduceat(np.where(path == np.repeat(peak, counts), np.arange(len(path)), len(path)), starts)
        wide = np.maximum.reduceat(abs(values), starts) > np.finfo(float).max / 4
        values = values * np.repeat(np.where(wide, 0.25, 1.0), counts)
        delta = np.where(good, values - np.repeat(values[anchor], counts), 0.0)
        center = np.add.reduceat(delta * root * root, starts)
        if "mean" in modes:
            mean = values[anchor] + center
            # A large anchor protects small differences in a bulk flow, but
            # can leave an artificial signal when opposite velocities cancel.
            cancel = abs(mean) < 0.25 * abs(center)
            if cancel.any():
                mean[cancel] = np.add.reduceat(values * root * root, starts)[cancel]
            mean *= np.where(wide, 4.0, 1.0)
            if origin is not None:
                mean += origin[active]
            result["mean"][active] = np.where(supported, mean, np.nan)
        if modes <= {"mean", "rms"}:
            return result
        delta -= np.repeat(center, counts)
        sigma = np.hypot.reduceat(delta * root, starts)
        if "skewness" in modes:
            z = delta / np.repeat(np.where(sigma > 0, sigma, 1.0), counts)
            third = np.add.reduceat((z * root) ** 2 * z, starts)
            result["skewness"][active] = np.where(sigma > 0, third, np.nan)
        sigma = np.where(supported, sigma, np.nan) * np.where(wide, 4.0, 1.0)
        if "std" in modes:
            result["std"][active] = sigma
        if "variance" in modes:
            result["variance"][active] = sigma**2
    return result


def distribution(pieces: _Pieces, modes: Sequence[str], origin: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Reduce a field/weight pair once, sharing sorted endpoints between quantiles."""
    pct = list(dict.fromkeys(m for m in modes if m.startswith("p")))
    shape = set(modes).difference(pct)
    result = _shape(pieces, shape, origin) if shape else {}
    if pct:
        # Keep output names and their order, even when numeric levels coincide.
        levels = dict.fromkeys(float(m[1:]) for m in pct)
        values = _percentiles(pieces, np.array(list(levels)))
        if origin is not None:
            values += origin
        by_level = dict(zip(levels, values, strict=True))
        result.update((m, by_level[float(m[1:])]) for m in pct)
    return result
