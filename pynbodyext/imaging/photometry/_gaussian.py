"""Gaussian detector probabilities, including faint wings of a correlated normal."""

from __future__ import annotations

import numpy as np
from scipy.special import ndtr, owens_t

from ._quadrature import rule


def _interval(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Evaluate a normal interval on the side away from a rounded CDF of one."""
    sign = np.where(a + b > 0, -1.0, 1.0)
    return np.abs(ndtr(sign * b) - ndtr(sign * a))


def _resolved(h: np.ndarray, k: np.ndarray, rho: float, root: float, span: float) -> np.ndarray:
    """Integrate across the narrower standardized cells with shared boundary probabilities."""
    order = 4 if span <= 0.015 else 7 if span <= 0.08 else 10 if span <= 0.22 else 13
    nodes, weights = rule(order)
    widths = np.diff(h)
    out = np.zeros((len(k) - 1, len(widths)))
    rows = max(1, 262144 // len(widths))
    for z, w in zip(nodes, weights, strict=True):
        x = h[:-1] + (z + 0.5) * widths
        mass = w * np.abs(widths) * np.exp(-0.5 * x * x) / np.sqrt(2 * np.pi)
        for i in range(0, len(k) - 1, rows):
            # One CDF per boundary. On opposite sides of zero the excluded
            # tails sum to the complement of the interval.
            t = (k[i : i + rows + 1, None] - rho * x) / root
            tail = ndtr(-np.abs(t))
            lower, upper = tail[:-1], tail[1:]
            across = (t[:-1] < 0) != (t[1:] < 0)
            out[i : i + rows] += mass * np.where(across, 1 - lower - upper, np.abs(upper - lower))
    return out


def _wings(values: np.ndarray, h: np.ndarray, k: np.ndarray, rho: float, root: float) -> None:
    """Reintegrate pixels where subtracting four corner CDFs loses the signal.

    Given X=x, Y has mean rho*x and dispersion root. Reflect Y so the
    regression coefficient is positive. Omit tails past 38 standard
    deviations, below the smallest normal double. Bound interval lengths
    by the conditional scale so a narrow inclined source is still resolved.
    """
    k = k.ravel() * np.sign(rho)
    rho = abs(rho)
    xl, xr = np.minimum(h[:-1], h[1:]), np.maximum(h[:-1], h[1:])
    yl, yr = np.minimum(k[:-1], k[1:]), np.maximum(k[:-1], k[1:])
    faint = values < 1e-12
    values[faint] = 0
    rows, cols = np.nonzero(faint & ((xl < 38) & (xr > -38)) & ((yl < 38) & (yr > -38))[:, None])
    if not len(rows):
        return
    lo = np.maximum(np.maximum(xl[cols], -38), (yl[rows] - 38 * root) / rho)
    hi = np.minimum(np.minimum(xr[cols], 38), (yr[rows] + 38 * root) / rho)
    valid = hi > lo
    rows, cols, lo, hi = rows[valid], cols[valid], lo[valid], hi[valid]
    counts = np.ceil((hi - lo) / root).astype(np.intp)
    width = (hi - lo) / counts
    ids = np.repeat(np.arange(len(rows)), counts)
    sub = np.arange(len(ids)) - np.repeat(np.cumsum(counts) - counts, counts)
    z, w = rule(20)
    for start in range(0, len(ids), 8192):
        i = ids[start : start + 8192]
        offsets = sub[start : start + 8192, None] + z + 0.5
        x = lo[i, None] + width[i, None] * offsets
        y = rows[i, None]
        mass = _interval((yl[y] - rho * x) / root, (yr[y] - rho * x) / root) * np.exp(-0.5 * x * x)
        integrals = width[i] * np.einsum("ij,j->i", mass, w) / np.sqrt(2 * np.pi)
        np.add.at(values, (rows[i], cols[i]), integrals)


def gaussian_pixels(x: np.ndarray, y: np.ndarray, sigma: float, q: float, pa: float) -> np.ndarray:
    """Integrate a unit Gaussian from corner CDFs and conditional tail probabilities."""
    c, s = np.cos(np.deg2rad(pa)), np.sin(np.deg2rad(pa))
    sx, sy = np.hypot(c, q * s), np.hypot(s, q * c)
    rho = (1 - q * q) * c * s / (sx * sy)
    h, k = x / (sx * sigma), y[:, None] / (sy * sigma)
    if abs(rho) < 1e-14:
        return _interval(h[:-1], h[1:]) * _interval(k[:-1], k[1:])

    # Owen's reduction of the bivariate CDF. Avoid division by zero at edges
    # through the source centre and subtraction in sqrt(1-rho**2).
    root = q / (sx * sy)
    # A conditional rule uses one CDF per shared detector boundary when
    # either axis is well resolved. This also avoids four-corner subtraction.
    span_x = np.max(np.abs(np.diff(h))) / root
    span_y = np.max(np.abs(np.diff(k.ravel()))) / root
    if min(span_x, span_y) <= 0.45:
        if span_x <= span_y:
            return _resolved(h, k.ravel(), rho, root, span_x)
        return _resolved(k.ravel(), h, rho, root, span_y).T

    h0, k0 = h == 0, k == 0
    a = (k / np.where(h0, 1, h) - rho) / root
    b = (h / np.where(k0, 1, k) - rho) / root
    cdf = 0.5 * (ndtr(h) + ndtr(k)) - owens_t(h, a) - owens_t(k, b) - 0.5 * ((h < 0) != (k < 0))
    cdf = np.where(h0, 0.5 * ndtr(k) + owens_t(k, rho / root), cdf)
    cdf = np.where(k0, 0.5 * ndtr(h) + owens_t(h, rho / root), cdf)
    direction = np.sign((x[-1] - x[0]) * (y[-1] - y[0]))
    values = direction * np.diff(np.diff(cdf, axis=1), axis=0)
    _wings(values, h, k, rho, root)
    return values
