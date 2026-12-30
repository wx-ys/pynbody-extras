"""Time quadrature and dimensionless coverage diagnostics for finite orbit samples."""

import numpy as np


def time_measure(time: np.ndarray) -> np.ndarray:
    """Trapezoidal node weights on a strictly monotone clock in either direction."""
    step = np.diff(time)
    if time.ndim != 1 or not step.size or not np.isfinite(time).all() or not ((step > 0).all() or (step < 0).all()):
        raise ValueError("A residence measure requires a strictly monotone finite clock.")
    weights = np.zeros_like(time, dtype=float)
    weights[:-1] += step
    weights[1:] += step
    return weights / (2 * (time[-1] - time[0]))


def strata(dwell: np.ndarray, count: int, size: int, rng: np.random.Generator) -> np.ndarray:
    """Draw one quadrature node per equal-time stratum independently for each orbit."""
    cumulative = np.cumsum(dwell)
    cumulative[-1] = 1
    phase = (np.arange(size) + rng.random((count, size))) / size
    return np.searchsorted(cumulative, phase, side="right")


def coverage(q: np.ndarray, v: np.ndarray, dwell: np.ndarray) -> dict[str, np.ndarray]:
    """Measure full-clock radius, rotation and a half-crossing duration proxy.

    q and v have shape (times, orbits, 3) in figure axes. v contains
    inertial velocities. A libration or a harmonic can dominate the
    fastest resolved coordinate. Crossings do not prove phase mixing.
    """
    r2 = np.einsum("tni,tni->tn", q, q)
    v2 = np.einsum("tni,tni->tn", v, v)
    r = np.sqrt(r2)
    lz = dwell @ (q[..., 0] * v[..., 1] - q[..., 1] * v[..., 0])
    norm = np.sqrt((dwell @ r2) * (dwell @ v2))
    circularity = np.divide(lz, norm, out=np.full_like(lz, np.nan), where=norm > 0)
    low, high = q.min(axis=0), q.max(axis=0)
    above = q > (low + high) * 0.5
    cycles = np.count_nonzero(above[:-1] != above[1:], axis=0) / 2.0
    cycles[high - low < 1e-8 * r.max(axis=0)[:, None]] = 0
    return {
        "mean_radius": dwell @ r,
        "min_radius": r.min(axis=0),
        "max_radius": r.max(axis=0),
        "mean_lz": lz,
        "circularity": circularity,
        "cycles": cycles,
    }
