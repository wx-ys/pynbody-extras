"""Positive path distributions for constant and piecewise affine sightlines."""

from collections.abc import Sequence
from math import fsum

import numpy as np

from . import transfer

_Pieces = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]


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
    hit = np.searchsorted(sums, levels * sums[-1] / 100)
    return np.where(levels == 100, values[-1], values[np.minimum(hit, len(values) - 1)])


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

    def cdf(value: float) -> float:
        m = (lo < value) & (hi > value)
        # Halving protects differences between opposite float limits.
        left, right = lo[m], hi[m]
        scale = np.where(np.maximum(abs(left), abs(right)) > np.finfo(float).max / 2, 0.5, 1.0)
        t = (value * scale - left * scale) / (right * scale - left * scale)
        return fsum(np.concatenate((mass[hi <= value], t * ((2 - t) * a[m] + t * b[m]))))

    for i, q in enumerate(levels):
        target = q * total / 100
        if q in (0, 100):
            out[i] = knots[0 if q == 0 else -1]
            continue
        l, r = 0, len(knots) - 1
        while l < r:
            mid = (l + r) // 2
            if cdf(knots[mid]) < target:
                l = mid + 1
            else:
                r = mid
        if l == 0:
            out[i] = knots[0]
            continue
        lower, upper = knots[l - 1], knots[l]
        out[i] = _inside_interval(lower, upper, target - cdf(lower), lo, hi, a, b)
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


def _shape(pieces: _Pieces, modes: set[str], origin: np.ndarray | None) -> dict[str, np.ndarray]:
    """Integrate up to degree four, including the linear weight, with three Gauss points."""
    x, y, a, b, offsets = pieces
    result = {mode: np.full(len(offsets) - 1, np.nan) for mode in modes}
    counts = np.diff(offsets)
    active = counts > 0
    if not active.any():
        return result
    starts, counts = offsets[:-1][active], counts[active]
    if x is y:
        values, path = x, a
    else:
        nodes = np.array([-0.5 * np.sqrt(0.6), 0.0, 0.5 * np.sqrt(0.6)]) + 0.5
        values = np.where((x == y)[:, None], x[:, None], (1 - nodes) * x[:, None] + nodes * y[:, None]).ravel()
        path = (((1 - nodes) * a[:, None] + nodes * b[:, None]) * (np.array([5.0, 8.0, 5.0]) / 18)).ravel()
        starts, counts = starts * 3, counts * 3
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
    if "skewness" in modes:
        # Translate before computing moments. Exclude unsupported samples from
        # the origin and scale so outliers of zero mass cannot bias the result.
        anchor = np.minimum.reduceat(np.where(path == np.repeat(peak, counts), np.arange(len(path)), len(path)), starts)
        wide = np.maximum.reduceat(abs(values), starts) > np.finfo(float).max / 4
        values = values * np.repeat(np.where(wide, 0.25, 1.0), counts)
        delta = np.where(good, values - np.repeat(values[anchor], counts), 0.0)
        delta -= np.repeat(np.add.reduceat(delta * root * root, starts), counts)
        sigma = np.hypot.reduceat(delta * root, starts)
        z = delta / np.repeat(np.where(sigma > 0, sigma, 1.0), counts)
        third = np.add.reduceat((z * root) ** 2 * z, starts)
        result["skewness"][active] = np.where(sigma > 0, third, np.nan)
    return result


def distribution(pieces: _Pieces, modes: Sequence[str], origin: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Reduce a field/weight pair once, sharing sorted endpoints between quantiles."""
    pct = list(dict.fromkeys(m for m in modes if m.startswith("p")))
    shape = set(modes).difference(pct)
    result = _shape(pieces, shape, origin) if shape else {}
    if pct:
        levels = np.array([float(m[1:]) for m in pct])
        values = _percentiles(pieces, levels)
        if origin is not None:
            values += origin
        result.update(zip(pct, values, strict=True))
    return result
