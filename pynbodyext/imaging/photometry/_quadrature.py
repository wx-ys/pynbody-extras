"""Common pixel rules and radial integrals for profiles with a resolved break scale."""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np
from scipy.interpolate import CubicHermiteSpline
from scipy.special import roots_legendre

if TYPE_CHECKING:
    from collections.abc import Callable


@lru_cache(maxsize=64)
def rule(order: int) -> tuple[np.ndarray, np.ndarray]:
    """Gauss nodes and weights on a unit interval centred at zero."""
    nodes, weights = roots_legendre(order)
    return nodes * 0.5, weights * 0.5


@lru_cache(maxsize=32)
def nested(order: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Clenshaw-Curtis weights on [0, 1], including both endpoints and a half-size rule."""

    def weights(n: int) -> np.ndarray:
        k = np.arange(n + 1)
        # Integrals of T_k(2x-1) vanish for odd k and equal 1/(1-k²) otherwise.
        moments = np.zeros(n + 1)
        moments[::2] = 1 / (1 - k[::2] ** 2)
        return np.linalg.solve(np.cos(np.pi / n * np.outer(k, k)), moments)

    n = max(10, order)
    return (1 + np.cos(np.linspace(0, np.pi, 2 * n + 1))) / 2, weights(2 * n), weights(n)


def cumulative(
    log_density: Callable[[np.ndarray], np.ndarray],
    rb: float,
    low: float,
    high: float,
    slope: float,
    features: np.ndarray,
) -> tuple[float, Callable[[np.ndarray], np.ndarray]]:
    """Integrate dF/dx = r² I(r), x = log(r/rb), with an analytic inner tail.

    Both tabulated profiles tend to (r/rb)**(-slope) at the inner boundary.
    Integrate from zero through that asymptote even for steep cusps. Use the
    same cell integrals for total normalization and sector integration.
    """
    x = np.unique(np.r_[np.arange(low, high, 1 / 48), high, np.clip(features, low, high)])
    x = x[np.r_[np.diff(x) > 1.0e-13, True]]
    width = np.diff(x)
    z, w = rule(6)
    nodes = x[:-1, None] + (z + 0.5) * width[:, None]
    increments = width * np.einsum("ij,j->i", np.exp(2 * nodes + log_density(nodes)), w)
    power = 2 - slope
    central = np.exp(power * x[0]) / power
    f = np.r_[central, increments].cumsum()
    # Limit slopes to preserve monotonicity where a sharp truncation has
    # saturated to machine precision.
    slopes = np.exp(2 * x + log_density(x))
    limit = 3 * np.diff(f) / width
    slopes[:-1] = np.minimum(slopes[:-1], limit)
    slopes[1:] = np.minimum(slopes[1:], limit)
    interp = CubicHermiteSpline(x, f / f[-1], slopes / f[-1])

    def enclosed(r: np.ndarray) -> np.ndarray:
        t = np.log(np.maximum(r / rb, np.finfo(float).tiny))
        out = interp(np.clip(t, x[0], x[-1]))
        inner = np.exp(power * np.minimum(t, x[0])) / (power * f[-1])
        return np.where(r == 0, 0.0, np.where(t < x[0], inner, out))

    return float(rb * rb * f[-1]), enclosed
