"""Local quadrature of extended sources on a rectangular detector."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ._profiles import angular_area, angular_scale
from ._quadrature import nested, rule

if TYPE_CHECKING:
    from collections.abc import Callable

    from ._profiles import Law, Modes


def _resample(
    flux: np.ndarray,
    density: Callable[..., np.ndarray],
    x: np.ndarray,
    y: np.ndarray,
    dx: np.ndarray,
    dy: np.ndarray,
    mask: np.ndarray,
    nx: int,
    ny: int,
) -> None:
    """Replace pixel means in a sparse region without a full oversampled image."""
    i, j = np.nonzero(mask)
    if not len(i):
        return
    zx, wx = rule(nx)
    zy, wy = rule(ny)
    batch = max(1, 262144 // (nx * ny))
    for start in range(0, len(i), batch):
        r, c = i[start : start + batch], j[start : start + batch]
        xx = x[c, None, None] + dx[c, None, None] * zx
        yy = y[r, None, None] + dy[r, None, None] * zy[:, None]
        flux[r, c] = np.einsum("ijk,j,k->i", density(xx, yy), wy, wx)


def _deformed(
    law: Law,
    radius: np.ndarray,
    normal: np.ndarray,
    turn: np.ndarray,
    outside: np.ndarray,
    edge: np.ndarray,
    left: np.ndarray,
    width: np.ndarray,
    power: float,
    modes: Modes,
    order: int,
) -> np.ndarray:
    """Integrate a deformed isophote over oriented pixel edges.

    A ray at angle theta stretches by w(theta). Its radial integral is
    F(w r)/w². Subtract the complete ray on pixels excluding the origin,
    where the signed winding is zero. This keeps empty exterior pixels
    exactly empty even for very thin compact sources.
    """
    assert law.enclosed is not None
    nodes, fine, coarse = nested(order)
    total = np.zeros_like(radius)
    for depth in range(21):
        t = left[:, None] + nodes * width[:, None]
        theta = normal[edge, None] - turn[edge, None] * t
        w = angular_scale(theta, power, modes)
        f = law.enclosed(radius[edge, None] * w / np.cos(t))
        values = (f - outside[edge, None]) / w**2
        estimate = width * np.einsum("ij,j->i", values, fine)
        check = width * np.einsum("ij,j->i", values[:, ::2], coarse)
        split = (abs(estimate - check) > 2.0e-11) & (depth < 20)
        keep = ~split
        total += np.bincount(edge[keep], weights=estimate[keep], minlength=len(total))
        if not split.any():
            break
        half = width[split] / 2
        edge = np.tile(edge[split], 2)
        left = np.concatenate((left[split], left[split] + half))
        width = np.tile(half, 2)
    return total / angular_area(power, modes)


def _ellipse_pixels(
    law: Law,
    x: np.ndarray,
    y: np.ndarray,
    dx: np.ndarray,
    dy: np.ndarray,
    c: float,
    s: float,
    q: float,
    order: int,
    boxiness: float | None,
    modes: Modes,
) -> np.ndarray:
    """Integrate oriented sectors of pixels transformed to circular coordinates.

    Along each edge the radius is d / cos(t), where d is the perpendicular
    distance of its supporting line to the centre. Sum signed wedges with
    radial integral enclosed(r) and angular measure dt / (2 pi). No sampling
    of a cusp or of the thin direction in detector coordinates is required.
    """
    assert law.enclosed is not None
    ax, ay = np.hypot(c, s / q), np.hypot(s, c / q)
    dot = c * s * (1 - q**-2)
    xl, xr = x - dx / 2, x + dx / 2
    yb, yt = y - dy / 2, y + dy / 2
    distance = np.concatenate((-yb / ax, yt / ax, -xl / ay, xr / ay)) / q
    mid = np.concatenate(
        (ax * x + yb * dot / ax, ax * x + yt * dot / ax, ay * y + xl * dot / ay, ay * y + xr * dot / ay)
    )
    half = np.concatenate((ax * dx, ax * dx, ay * dy, ay * dy)) / 2
    d = np.abs(distance)
    lo, hi = np.arctan2(mid - half, d), np.arctan2(mid + half, d)
    # Split at extrema, truncations and ring flanks. Bound successive radii
    # ratios near a grazing edge, including subpixel displacements.
    steps = np.arctan(2.0 ** np.arange(0, 44, 2))
    splits = np.broadcast_to(steps, (len(lo), len(steps)))
    if law.knots:
        knots = np.arccos(np.minimum(1, d[:, None] / np.array(law.knots)))
        splits = np.concatenate((splits, knots), axis=1)
    deformed = boxiness is not None or bool(modes)
    if deformed:
        # Tangents point along increasing x or y in the circularized plane.
        # The closest point of a supporting line sets the angular origin.
        tangent = np.repeat([np.arctan2(-s / q, c), np.arctan2(c / q, s)], 2 * len(x))
        turn = np.sign(distance) * np.repeat([-1, 1, 1, -1], len(x))
        normal = tangent + turn * (np.pi / 2)
        cardinal = (normal * turn) % (np.pi / 2)
        splits = np.column_stack((splits, cardinal, np.pi / 2 - cardinal))
        if modes:
            spacing = np.pi / (2 * max(m for m, _, _ in modes))
            extra = np.arange(spacing, np.pi / 2, spacing)
            splits = np.column_stack((splits, np.broadcast_to(extra, (len(lo), len(extra)))))
    midpoints = np.column_stack((-splits, splits, np.zeros_like(lo)))
    intervals = np.column_stack((lo, np.sort(np.clip(midpoints, lo[:, None], hi[:, None])), hi))
    lengths = np.diff(intervals)
    i, j = np.nonzero((lengths > 0) & (d[:, None] > 0))
    if deformed:
        outside = np.tile((abs(x) > dx / 2) | (abs(y) > dy / 2), 4)
        integrals = _deformed(
            law, d, normal, turn, outside, i, intervals[i, j], lengths[i, j], 2 + (boxiness or 0.0), modes, order
        )
        return np.maximum((np.sign(distance) * integrals).reshape(4, -1).sum(axis=0), 0)
    nodes, weights = rule(max(16, 2 * order))
    angles = intervals[i, j, None] + (nodes + 0.5) * lengths[i, j, None]
    fraction = law.enclosed(d[i, None] / np.cos(angles))
    if law.truncated:
        # Integrate the complementary tail on exterior pixels. Empty wedges
        # then contribute identically zero instead of cancelling to roundoff.
        outside = (abs(x) > dx / 2) | (abs(y) > dy / 2)
        fraction -= outside[i % len(x), None]
    mean = np.einsum("ij,j->i", fraction, weights)
    integrals = np.bincount(i, weights=lengths[i, j] * mean, minlength=len(lo))
    area = (np.sign(distance) * integrals).reshape(4, -1).sum(axis=0)
    return np.maximum(area / (2 * np.pi), 0)


def central_pixels(
    law: Law,
    x: np.ndarray,
    y: np.ndarray,
    dx: np.ndarray,
    dy: np.ndarray,
    pars: dict[str, float],
    order: int,
    modes: Modes,
) -> np.ndarray:
    """Integrate a core to the cell boundaries."""
    pa = np.deg2rad(pars["pa"])
    return _ellipse_pixels(law, x, y, dx, dy, np.cos(pa), np.sin(pa), pars["q"], order, pars.get("boxiness"), modes)


def inner_cells(offset: np.ndarray, width: np.ndarray) -> np.ndarray:
    """Select the central quadrature patch on one detector axis."""
    return abs(offset) < 2.5 * width


def resolved_ellipse(span: float, scale: float, q: float, n: float) -> bool:
    """Return whether only the central region needs finer quadrature."""
    return span < 0.7 * scale and q > 0.35 and n >= 0.5


def refine(
    flux: np.ndarray,
    density: Callable[..., np.ndarray],
    x: np.ndarray,
    y: np.ndarray,
    dx: np.ndarray,
    dy: np.ndarray,
    order: int,
    profile: str,
    pars: dict[str, float],
    modes: Modes,
    law: Law,
) -> bool:
    """Cover unresolved rings, truncations and thin minor axes away from the origin."""
    inner = inner_cells(y, dy)[:, None] & inner_cells(x, dx)
    pa, q = np.deg2rad(pars["pa"]), pars["q"]
    c, s = np.cos(pa), np.sin(pa)
    # Bounds on the elliptical distance traversed along each pixel dimension.
    rx = dx * np.hypot(c, s / q)
    ry = dy * np.hypot(s, c / q)
    span = max(rx.max(), ry.max())
    shape = 2 ** (1 / (2 + pars.get("boxiness", 0)) - 0.5)
    amplitude = sum(abs(a) for _, a, _ in modes)
    low, high = min(1, shape) * (1 - amplitude), max(1, shape) * (1 + amplitude)
    radius = 0.0
    # The largest order is bounded even for formally unresolved components.
    # Users should repeat extreme fits at finer detector sampling.
    base, factor = max(6, order), 2.0
    polar = False
    if profile in ("ring", "gaussian"):
        scale, radius = pars["sigma"], pars.get("r0", 0.0)
        width = 8 * scale
        polar = span > 3 * scale
    elif profile in ("ferrers", "lens"):
        scale = pars["a"] / 5
        width = pars["a"]
        base = max(10, order)
        polar = span > 1.5 * scale or pars.get("alpha", 1.0) < 0.5
    elif profile == "broken_exponential":
        scale = min(pars["h"], pars["h_outer"], 2 * pars["width"])
        width = pars["rb"] + 6 * pars["h_outer"]
        polar = span > 3 * scale or q < 0.2
    elif profile in ("sersic", "core_sersic", "exponential"):
        scale = pars["h"] if profile == "exponential" else pars["re"]
        width = 5 * span
        polar = span > 3 * scale or q < 0.2 or pars.get("n", 1) < 0.5
        if resolved_ellipse(span, scale, q, pars.get("n", 1.0)) and not modes:
            _resample(flux, density, x, y, dx, dy, inner, base, base)
            return False
    else:
        _resample(flux, density, x, y, dx, dy, inner, base, base)
        return False
    r = np.hypot(c * x + s * y[:, None], (c * y[:, None] - s * x) / q)
    half = (rx + ry[:, None]) * 0.5
    region = ((r - half) * low <= radius + width) & ((r + half) * high >= radius - width)
    if polar and law.enclosed is not None:
        i, j = np.nonzero(region | inner)
        batch = 128 if modes or "boxiness" in pars else 1024
        for start in range(0, len(i), batch):
            row, col = i[start : start + batch], j[start : start + batch]
            total = _ellipse_pixels(law, x[col], y[row], dx[col], dy[row], c, s, q, order, pars.get("boxiness"), modes)
            flux[row, col] = total / (dx[col] * dy[row])
        return True
    factor *= high + sum(abs(m * a) for m, a, _ in modes)
    nx = min(192, base + int(np.ceil(factor * rx.max() / scale)))
    ny = min(192, base + int(np.ceil(factor * ry.max() / scale)))
    _resample(flux, density, x, y, dx, dy, region | inner, nx + nx % 2, ny + ny % 2)
    return False
