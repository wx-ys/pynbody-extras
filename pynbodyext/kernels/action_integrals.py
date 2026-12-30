"""Batch quadrature of a separated oscillation and its Hamilton–Jacobi derivatives."""

from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.special import roots_legendre

from pynbodyext.kernels.orbit_units import Field

Function = Callable[[np.ndarray, np.ndarray], np.ndarray]


@dataclass(frozen=True)
class Motion:
    """Momentum squared, coordinate metric and derivatives of half the squared momentum."""

    squared: Function
    weights: Function
    coordinate: np.ndarray
    momentum: np.ndarray
    scale: np.ndarray
    maximum: np.ndarray
    vertical: bool = False
    from_turn: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray] | None = None


@dataclass(frozen=True)
class Integral:
    """One action, its derivatives and the derivatives along the observed path."""

    action: np.ndarray
    jacobian: np.ndarray
    path: np.ndarray


@dataclass(frozen=True)
class Oscillation:
    """A pair of independent rules on the same connected allowed interval."""

    lo: np.ndarray
    hi: np.ndarray
    fixed: np.ndarray
    harmonic: np.ndarray
    fine: Integral
    coarse: Integral


@lru_cache(maxsize=3)
def _chord_nodes(order: int) -> tuple[np.ndarray, np.ndarray]:
    x, w = roots_legendre(order)
    return (x + 1) * 0.5, w * 0.5


def chord_work(field: Field, start: np.ndarray, delta: np.ndarray, order: int) -> np.ndarray:
    """Line integral of the conservative force along a batch of chords."""
    nodes, weights = _chord_nodes(order)
    result = np.empty(len(start))
    batch = 131072 // order
    for begin in range(0, len(start), batch):
        rows = slice(begin, begin + batch)
        points = start[rows][None] + nodes[:, None, None] * delta[rows]
        force = field(points.reshape(-1, 3))[1].reshape(order, -1, 3)
        result[rows] = np.einsum("i,ijk,jk->j", weights, force, delta[rows])
    return result


def radial_work(field: Field, start: np.ndarray, dr: np.ndarray, angular: np.ndarray) -> np.ndarray:
    """Integral of the effective radial acceleration from a nearby turning point."""
    nodes, weights = _chord_nodes(4)
    result = np.empty_like(dr)
    for begin in range(0, len(dr), 32768):
        rows = slice(begin, begin + 32768)
        x = start[rows, None] + dr[rows, None] * nodes
        q = np.zeros((x.size, 3))
        q[:, 0] = x.ravel()
        acceleration = field(q)[1][:, 0].reshape(x.shape)
        net = acceleration + (angular[rows, None] / x) ** 2 / x
        result[rows] = dr[rows] * (net @ weights)
    return result


def potential_drop(
    field: Field, initial: np.ndarray, final: np.ndarray, r: np.ndarray, z: np.ndarray, dr: np.ndarray, dz: np.ndarray
) -> np.ndarray:
    """Resolve Phi(start) minus Phi(end) even inside a nearly harmonic core.

    On short chords integrate the force with the two-point Gauss rule.
    In a deep core the potential can round to a constant over the *entire*
    orbit. Use longer chords only if independent force integrals agree.
    Coordinate increments preserve second-order shifts near the plane.
    """
    difference = initial - final
    good = np.isfinite(difference)
    short = good & (dr * dr + dz * dz <= 1e-8 * (r * r + z * z))
    small = good & ~short & (np.abs(difference) <= 1e-7 * np.abs(initial))
    if not (short | small).any():
        return difference
    r, z, dr, dz = np.broadcast_arrays(r, z, dr, dz)
    for mask, order in ((short, 2), (small, 4)):
        if not mask.any():
            continue
        zero = np.zeros(mask.sum())
        start = np.column_stack((r[mask], zero, z[mask]))
        delta = np.column_stack((dr[mask], zero, dz[mask]))
        work = chord_work(field, start, delta, order)
        if order == 4:
            fine = chord_work(field, start, delta, 8)
            agree = np.abs(fine - work) <= 1e-9 * np.abs(fine)
            work = np.where(agree, fine, difference[mask])
        difference[mask] = work
    return difference


def _root(motion: Motion, direction: int, endpoint: np.ndarray, through_origin: np.ndarray) -> np.ndarray:
    """Find the first forbidden point in either direction, then bisect the bracket."""
    current = np.abs(motion.coordinate)
    root = np.where(endpoint, current, np.nan)
    if direction < 0:
        root[through_origin] = 0.0
    elif motion.vertical:
        root[through_origin] = motion.maximum[through_origin]
    active = np.flatnonzero(~np.isfinite(root))
    inside = current.copy()
    outside = np.full_like(root, np.nan)
    # The pericentre of a near-radial point-mass orbit scales as L².
    for _ in range(304 if direction < 0 else 144):
        if not len(active):
            break
        x = inside[active]
        if direction < 0:
            trial = x / 1.32
        else:
            trial = np.minimum(np.maximum(1.32 * x, 1e-4 * motion.scale[active]), motion.maximum[active])
        q = motion.squared(trial, active)
        hit = np.isfinite(q) & (q <= 0)
        outside[active[hit]] = trial[hit]
        move = (q > 0) & np.isfinite(q) & (trial != x)
        active = active[move]
        inside[active] = trial[move]
    rows = np.flatnonzero(np.isfinite(outside))
    if len(rows):
        a, b = inside[rows], outside[rows]
        # A plane crossing may start exactly at zero with a tiny positive
        # amplitude. Resolve the bracket relative to that amplitude.
        for _ in range(96):
            middle = a + (b - a) / 2
            if not np.any((middle != a) & (middle != b)):
                break
            q = motion.squared(middle, rows)
            a = np.where(q > 0, middle, a)
            b = np.where(q <= 0, middle, b)
        root[rows] = np.where(np.abs(a - b) <= 8e-15 * motion.scale[rows] + 8e-15 * a, (a + b) / 2, np.nan)
    return root


@lru_cache(maxsize=16)
def _nodes(order: int) -> tuple[np.ndarray, np.ndarray]:
    """Cancel square-root endpoint singularities by a sine-squared substitution."""
    x, w = roots_legendre(order)
    u = (x + 1) * np.pi / 4
    return np.sin(u) ** 2, np.sin(2 * u) * w * np.pi / 4


def _rule(motion: Motion, lo: np.ndarray, hi: np.ndarray, order: int, *, upper: np.ndarray | None = None) -> np.ndarray:
    """Integrate p and the three derivatives of p on each allowed interval."""
    rows = np.flatnonzero(hi > lo)
    out = np.full((len(lo), 4), np.nan)
    if not len(rows):
        return out
    t, w = _nodes(order)
    left, right = lo[rows, None], hi[rows, None]
    length = right - left
    x = left + length * t
    dx = length * w
    # Resolve the narrow angular-momentum barrier on eccentric trajectories.
    if not motion.vertical:
        use = (left[:, 0] > 0) & (left[:, 0] < 0.05 * right[:, 0])
        h = np.log(right[use] / left[use])
        x[use] = left[use] * np.exp(t * h)
        dx[use] = x[use] * h * w
    flat, idx = x.ravel(), np.repeat(rows, order)
    # On a narrow radial interval, x - turning_point can lose its
    # significant digits. Retain the exact displacement of the node.
    close = length[:, 0] < 0.01 * left[:, 0]
    if motion.from_turn is None or not close.any():
        squared = motion.squared(flat, idx)
    else:
        turn = t > 0.5 if upper is None else upper[rows[close], None]
        anchor = np.where(turn, right[close], left[close])
        # Mirror the nodes to avoid subtracting t from unity at the upper turn.
        delta = length[close] * np.where(turn, -t[::-1], t)
        position = np.broadcast_to(anchor, delta.shape)
        indices = idx.reshape(x.shape)
        q = motion.from_turn(position.ravel(), delta.ravel(), indices[close].ravel())
        values = np.empty_like(x)
        values[close] = q.reshape(-1, order)
        if not close.all():
            other = motion.squared(x[~close].ravel(), indices[~close].ravel())
            values[~close] = other.reshape(-1, order)
        squared = values.ravel()
    weights = motion.weights(flat, idx)
    p = np.sqrt(np.where(squared > 0, squared, np.nan))
    scale = weights[:, 0] * dx.ravel()
    out[rows, 0] = (scale * p).reshape(-1, order).sum(axis=1)
    out[rows, 1:] = np.einsum("ij,ijk->ik", (scale / p).reshape(-1, order), weights[:, 1:].reshape(-1, order, 3))
    return out


def _small_amplitude(
    motion: Motion, x: np.ndarray, h: np.ndarray, plus: np.ndarray, minus: np.ndarray, curvature: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Resolve the centre relative to x, before rounding the two nearly coincident roots."""
    offset = np.full(len(x), np.nan)
    fine = curvature.copy()
    coarse = curvature.copy()
    if motion.vertical:
        offset[x == 0] = 0.0
        return offset, fine, coarse
    # Q(x+s) = p² + 2 k d s - k s² + c s³ + ... with d the shift
    # to the local minimum of the effective potential to first order.
    rows = np.flatnonzero(
        (curvature > 0)
        & (np.abs(plus - minus) < 0.5 * curvature * h * h)
        & (motion.momentum**2 < 0.05 * curvature * h * h)
        & (h > 0)
    )
    if len(rows):
        b = h[rows]
        p = motion.squared(x[rows] + 0.5 * b, rows)
        m = motion.squared(x[rows] - 0.5 * b, rows)
        k = (motion.momentum[rows] ** 2 - 0.5 * (p + m)) / (0.5 * b) ** 2
        slope = (plus[rows] - minus[rows]) / (2 * b)
        half = (p - m) / b
        cubic = 4 * (slope - half) / (3 * b**2)
        shift = (4 * half - slope) / (6 * curvature[rows])
        offset[rows] = shift
        fine[rows] = (4 * k - curvature[rows]) / 3 - 3 * cubic * shift
        coarse[rows] -= 3 * cubic * shift
    return offset, fine, coarse


def _limit(
    motion: Motion,
    whole: np.ndarray,
    partial: np.ndarray,
    rows: np.ndarray,
    curvature: np.ndarray,
    offset: np.ndarray,
    factor: float,
) -> None:
    """Evaluate the limiting action and Jacobian of a stable small oscillation."""
    shift = offset[rows]
    weights = motion.weights(np.abs(motion.coordinate[rows]) + shift, rows)
    k = np.sqrt(curvature[rows])
    p = np.abs(motion.momentum[rows])
    half_path = weights[:, 1:] * weights[:, :1] / k[:, None]
    whole[rows, 0] = factor * weights[:, 0] * (p * p / k + k * shift**2) / 2
    whole[rows, 1:] = factor * half_path
    partial[rows] = np.arctan2(p, k * shift)[:, None] * half_path


def _integral(
    motion: Motion,
    lo: np.ndarray,
    hi: np.ndarray,
    limit: np.ndarray,
    curvature: np.ndarray,
    offset: np.ndarray,
    order: int,
) -> Integral:
    whole = _rule(motion, lo, np.where(limit, lo, hi), order)
    position = np.abs(motion.coordinate)
    # Integrating almost the entire interval while only regularising its
    # first endpoint loses phase at apocentre. Use the nearer turning point.
    upper = position - lo > hi - position
    a, b = np.where(upper, position, lo), np.where(upper, hi, position)
    partial = _rule(motion, a, np.where(limit, a, b), order, upper=upper)[:, 1:]
    near = np.minimum(hi - lo, np.where(motion.vertical, motion.scale, position))
    tiny = np.flatnonzero(((b - a) < 1e-6 * near) & (b > a) & (motion.momentum != 0) & (upper | (not motion.vertical)))
    if len(tiny):
        # The simple-root limit avoids sampling distances below one ulp.
        weights = motion.weights(position[tiny], tiny)
        length = 2 * (b - a)[tiny] / np.abs(motion.momentum[tiny])
        partial[tiny] = weights[:, 1:] * (length * weights[:, 0])[:, None]
    partial[a == b] = 0
    partial[upper] = whole[upper, 1:] - partial[upper]
    factor = np.pi / 2 if motion.vertical else np.pi
    rows = np.flatnonzero(limit)
    if len(rows):
        _limit(motion, whole, partial, rows, curvature, offset, factor)
    path = np.where(motion.momentum[:, None] < 0, 2 * whole[:, 1:] - partial, partial)
    if motion.vertical:
        # Start on the upward equator crossing. Continue from the lower half.
        below = motion.coordinate < 0
        path[below] = np.where(
            motion.momentum[below, None] < 0,
            2 * whole[below, 1:] + partial[below],
            4 * whole[below, 1:] - partial[below],
        )
    return Integral(whole[:, 0] / factor, whole[:, 1:] / factor, path)


def integrate(
    motion: Motion, order: int, *, radial: np.ndarray | None = None, through_pole: np.ndarray | None = None
) -> Oscillation:
    """Resolve ordinary, reflected and stable degenerate turning points independently per row."""
    x = np.abs(motion.coordinate)
    rows = np.arange(len(x))
    rest = motion.momentum == 0
    h = 2e-5 * motion.scale
    if not motion.vertical:
        h = np.minimum(h, 0.1 * x)
    h = np.minimum(h, np.maximum(0, (motion.maximum - x) * 0.5))
    plus = motion.squared(x + h, rows)
    minus = motion.squared(np.abs(x - h), rows)
    # Only vanishing momenta can be turning points at the observed coordinate.
    with np.errstate(invalid="ignore", divide="ignore"):
        curvature = (motion.momentum**2 - (plus + minus) / 2) / h**2
    offset, fine_k, coarse_k = _small_amplitude(motion, x, h, plus, minus, curvature)
    limit = np.isfinite(offset) & (fine_k > 0) & (coarse_k > 0)
    if motion.vertical:
        limit &= rest
    else:
        limit &= offset**2 + motion.momentum**2 / np.where(limit, fine_k, 1) < (1e-6 * x) ** 2
    fixed = rest & limit & (np.abs(offset) <= 1e-13 * x)
    offset[fixed] = 0.0
    reflected = np.zeros(len(x), bool) if radial is None else radial
    lo = np.zeros_like(x) if motion.vertical else _root(motion, -1, (rest & (plus > minus)) | limit, reflected)
    pole = np.zeros(len(x), bool) if through_pole is None else through_pole
    hi = _root(motion, 1, (rest & (plus < minus)) | limit, pole)
    if not motion.vertical:
        amplitude = np.hypot(offset[limit], motion.momentum[limit] / np.sqrt(fine_k[limit]))
        lo[limit] = x[limit] + (offset[limit] - amplitude)
        hi[limit] = x[limit] + (offset[limit] + amplitude)
    # At an unstable equilibrium neither derivative supplies a positive period.
    lost = rest & ~limit & ((x == 0) if motion.vertical else (np.abs(plus - minus) <= 1e-3 * np.abs(plus + minus)))
    hi[lost] = np.nan
    fine = _integral(motion, lo, hi, limit, fine_k, offset, order)
    coarse = _integral(motion, lo, hi, limit, coarse_k, offset, order // 2)
    return Oscillation(lo, hi, fixed, limit, fine, coarse)
