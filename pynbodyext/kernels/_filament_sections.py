"""Quadrature positions, ownership and support on a branch's normal planes."""

from typing import Any

import numpy as np
from pynbody.array import SimArray

from pynbodyext.kernels.filaments import _box, _Graph, _Segments
from pynbodyext.util._integers import as_integer


def _ownership(g: _Graph, overlap: str) -> _Segments | None:
    """Index the complete network only once when partitioning multiple station blocks."""
    if overlap not in ("nearest", "independent"):
        raise ValueError("Choose nearest or independent overlap.")
    return _Segments(g) if overlap == "nearest" and len(g["length"]) > 1 else None


def _sections(
    g: _Graph, frame: _Graph, radii: np.ndarray, azimuths: int, index: _Segments | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return station/radius/angle positions, outward unit vectors and ownership."""
    count = as_integer(azimuths, "azimuths", 4)
    if tuple(g["axes"]) not in (("x", "y"), ("y", "z"), ("x", "z"), ("x", "y", "z")):
        raise ValueError("Expected physical spatial axes.")
    normal = frame["normal"][:, None, :]
    if normal.shape[-1] == 3:
        theta = np.arange(count) * 2 * np.pi / count
        cosine, sine = np.cos(theta[:, None]), np.sin(theta[:, None])
        if frame["reverse"]:
            # Reuse the same nodes even when the field ends exactly on a ring.
            order = (-np.arange(count)) % count
            cosine, sine = cosine[order], -sine[order]
        radial = normal * cosine + frame["binormal"][:, None, :] * sine
    else:
        radial = normal * np.array([[-1.0], [1.0]])
    box = _box(g)
    if box is not None and 2 * radii.max() >= box.min():
        raise ValueError("The outer radius must be smaller than half the shortest periodic side.")
    pos = np.asarray(frame["position"])[:, None, None, :] + radii[None, :, None, None] * radial[:, None, :, :]
    owner = np.ones(pos.shape[:-1], dtype=bool)
    if index is not None:
        nearest = index.query(pos.reshape(-1, pos.shape[-1]))
        owner = (nearest["branch"] == frame["branch"]).reshape(owner.shape)
    return pos, radial, owner


def _folded(curvature: np.ndarray, radius: Any) -> np.ndarray:
    """Exclude singular lateral charts, including numerically marginal radii."""
    # Norms of two differenced secants lose precision as sampling gets finer.
    # Protect the same narrow band around R*kappa == 1 in both consumers.
    return curvature * radius >= 1.0 - np.sqrt(np.finfo(float).eps)


def _components(velocity: np.ndarray, tangent: np.ndarray, radial: np.ndarray) -> dict[str, np.ndarray]:
    """Vector components in local cylindrical axes, or a plane's two signed rays."""
    axes = {"axial": tangent, "radial": radial}
    if velocity.shape[-1] == 3:
        axes["azimuthal"] = np.cross(tangent, radial)
    return {name: np.sum(velocity * direction, axis=-1) for name, direction in axes.items()}


def _crossing(radii: np.ndarray, mean: np.ndarray, complete: np.ndarray, level: np.ndarray) -> np.ndarray:
    """First downward crossing of a piecewise linear profile with uninterrupted support."""
    left, right = mean[:, :-1], mean[:, 1:]
    crossing = (left > level[:, None]) & (right <= level[:, None]) & np.logical_and.accumulate(complete, axis=1)
    rows = np.flatnonzero((mean[:, 0] > level) & crossing.any(axis=1))
    col = np.argmax(crossing[rows], axis=1)
    f0 = left[rows, col]
    f1 = right[rows, col]
    radius = np.full(len(mean), np.nan)
    radius[rows] = radii[col] + np.diff(radii)[col] * (f0 - level[rows]) / (f0 - f1)
    return radius


def _window_means(r: np.ndarray, f: np.ndarray, start: np.ndarray, stop: np.ndarray) -> np.ndarray:
    """Integrate nonnegative piecewise linear profiles without subtracting large cumulative areas."""
    left = np.searchsorted(r, start)
    right = np.searchsorted(r, stop, side="right") - 1
    a = np.interp(start, r, f)
    b = np.interp(stop, r, f)
    # Windows contained in one linear piece need only their endpoint values.
    mean = 0.5 * a + 0.5 * b
    rows = np.flatnonzero((left <= right) & (stop > start))
    if not len(rows):
        return mean
    lo, hi = left[rows], right[rows]
    integral = (r[lo] - start[rows]) * (0.5 * a[rows] + 0.5 * f[lo])
    integral += (stop[rows] - r[hi]) * (0.5 * b[rows] + 0.5 * f[hi])
    # Sum complete intervals [lo, hi) in disjoint blocks of doubling size.
    # An exterior peak, even on both sides, never enters a faint window.
    area = np.diff(r) * (0.5 * f[:-1] + 0.5 * f[1:])
    while np.any(lo < hi):
        i = np.flatnonzero((lo < hi) & (lo % 2 == 1))
        integral[i] += area[lo[i]]
        lo[i] += 1
        j = np.flatnonzero((lo < hi) & (hi % 2 == 1))
        hi[j] -= 1
        integral[j] += area[hi[j]]
        lo //= 2
        hi //= 2
        area = area[: len(area) // 2 * 2].reshape(-1, 2).sum(axis=1)
    mean[rows] = integral / (stop[rows] - start[rows])
    return mean


def _sliding_minimum(r: np.ndarray, density: np.ndarray, window: float) -> tuple[float, np.ndarray]:
    """Minimize the integral on every continuous window, including extrema between knots."""
    # The derivative of the integral equals the difference at the two edges.
    # It is linear between consecutive changes of either interpolation segment.
    knots = np.unique(np.clip(np.r_[r, r - window], 0, r[-1] - window))
    derivative = np.interp(knots + window, r, density) - np.interp(knots, r, density)
    ix = np.flatnonzero((derivative[:-1] < 0) & (derivative[1:] > 0))
    roots = knots[ix] - np.diff(knots)[ix] * derivative[ix] / np.diff(derivative)[ix]
    starts = np.sort(np.r_[knots, roots])
    means = _window_means(r, density, starts, np.minimum(starts + window, r[-1]))
    index = np.argmin(means)
    return max(0.0, float(means[index])), np.array([starts[index], starts[index] + window])


def _branch_density(
    radii: np.ndarray, density: SimArray, coverage: np.ndarray, ds: np.ndarray, folded: np.ndarray, window: float | None
) -> dict[str, Any]:
    """Weight each ring by supported arc length. Require all samples for a floor measurement."""
    w = ds[:, None] * np.where(folded, 0.0, coverage)
    weight = w.sum(axis=0)
    total = np.sum(w * np.where(w > 0, np.asarray(density), 0.0), axis=0)
    mean = np.divide(total, weight, out=np.full_like(weight, np.nan), where=weight > 0)
    out = {"branch_density": SimArray(mean, density.units), "branch_coverage": np.minimum(1, weight / ds.sum())}
    if window is not None:
        floor, interval, radius = np.nan, np.full(2, np.nan), np.nan
        if np.all(coverage == 1) and not np.any(folded) and np.isfinite(mean).all():
            floor, interval = _sliding_minimum(radii, mean, window)
            radius = _crossing(radii, mean[None, :], np.ones((1, len(radii) - 1), dtype=bool), np.array([2 * floor]))[0]
        out.update(
            floor_window=SimArray(window, "kpc"),
            floor_density=SimArray(floor, density.units),
            floor_interval=SimArray(interval, "kpc"),
            floor_radius=SimArray(radius, "kpc"),
        )
    return out


def _density_profile(
    radii: np.ndarray, mean: np.ndarray, coverage: np.ndarray, d: int, background: float
) -> dict[str, Any]:
    """Integrate a piecewise linear profile and find its first half-contrast crossing."""
    supported = (coverage == 1) & np.isfinite(mean)
    r0, r1 = radii[:-1], radii[1:]
    f0, f1 = mean[:, :-1], mean[:, 1:]
    if d == 3:
        contributions = np.pi / 3 * (r1 - r0) * ((2 * r0 + r1) * f0 + (r0 + 2 * r1) * f1)
    else:
        contributions = (r1 - r0) * (f0 + f1)
    complete = supported[:, :-1] & supported[:, 1:]
    cumulative = np.cumsum(np.where(complete, contributions, np.nan), axis=1)
    enclosed = np.column_stack([np.where(supported[:, 0], 0.0, np.nan), cumulative])
    level = 0.5 * (mean[:, 0] + background)
    width = 2 * _crossing(radii, mean, complete, level)
    return {
        "width": SimArray(width, "kpc"),
        "line_mass": SimArray(enclosed[:, -1], "Msol kpc^-1"),
        "enclosed_line_mass": SimArray(enclosed, "Msol kpc^-1"),
    }
