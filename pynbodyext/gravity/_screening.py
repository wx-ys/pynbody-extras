"""Radial filters, potential means and particle terms shared by periodic solvers."""

from __future__ import annotations

from math import erfc, pi, sqrt
from typing import TYPE_CHECKING

import numpy as np
from scipy import fft
from scipy.special import expn

from pynbodyext.util.deps import require_native_symbol

if TYPE_CHECKING:
    from ._contract import Targets
    from .base import Gravity


def radial_integral(u: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Return integral from 1 to infinity of exp(-u t - z/t) dt for each (z, u).

    A Plummer pair has q² = r² + h². Splitting the Gaussian integral for
    1/q introduces z = (alpha h)² and u = k²/(4 alpha²). Expanding exp(-z/t)
    uses generalized exponential integrals, with a direct positive quadrature
    for large z to avoid cancellation.
    """
    if not z.any():
        return np.broadcast_to(np.exp(-u) / u, (len(z), len(u)))
    result = np.empty((len(z), len(u)))
    small = z <= 1
    if small.any():
        zs = z[small, None]
        series = np.broadcast_to(np.exp(-u) / u, (len(zs), len(u))).copy()
        factor = np.ones_like(zs)
        for order in range(1, 21):
            factor *= -zs / order
            series += factor * expn(order, u)
            if np.max(np.abs(factor)) < 1e-17:
                break
        result[small] = series
    if not small.all():
        from scipy.integrate import quad_vec

        large = z[~small, None]

        def integrand(x: float) -> np.ndarray:
            return np.exp(-u / x - large * x) / x**2

        result[~small] = quad_vec(integrand, 0, 1, epsabs=1e-16, epsrel=2e-14)[0]
    return result


class Background:
    """Mean of the real-space kernel for max(source length, target length)."""

    def __init__(self, gravity: Gravity, box: float, alpha: float):
        self.alpha = alpha
        self.scale = np.pi / (alpha**2 * box**3)
        self.spline = gravity.tree_options.kernel.name == "Spline"
        self.mass = float(np.sum(gravity.mass, dtype=float))
        h = gravity.softening
        if h is None or not len(h) or h.min() == h.max():
            self.h = np.array([float(h[0]) if h is not None and len(h) else 0.0])
            m = np.array([self.mass])
        else:
            indices = np.argsort(h)
            self.h = np.asarray(h[indices], dtype=float)
            m = np.asarray(gravity.mass[indices], dtype=float)
        self.prefix = np.r_[0.0, np.cumsum(m)]
        self.suffix = np.r_[np.cumsum((m * self.mean(self.h))[::-1])[::-1], 0.0]

    def mean(self, h: np.ndarray) -> np.ndarray:
        """Subtract 3 pi h²/20V for the compact spline's potential deficit."""
        z = (self.alpha * h) ** 2
        return self.scale * (1 - 0.15 * z if self.spline else expn(2, z))

    def __call__(self, lengths: np.ndarray | None) -> float | np.ndarray:
        if lengths is None or self.h[0] >= np.max(lengths, initial=0.0):
            return float(self.suffix[0])
        indices = np.searchsorted(self.h, lengths, side="right")
        return self.suffix[indices] + self.prefix[indices] * self.mean(lengths)


def long_self(box: float, alpha: float, h: float) -> tuple[float, float]:
    """Exact continuous reciprocal sum at zero separation, including curvature.

    The coefficient of x^s in (sum_n x^(n²))³ counts all signed vectors
    of squared radius s. Compute the multiplicities once with a padded
    polynomial cube. Cubic symmetry makes each diagonal one third of the trace.
    """
    scale = (pi / (alpha * box)) ** 2
    radius = int(np.ceil(np.sqrt(42 / scale)))
    axis = np.bincount(np.arange(-radius, radius + 1) ** 2)
    size = fft.next_fast_len(3 * radius**2 + 1)
    counts = np.rint(fft.irfft(fft.rfft(axis, size) ** 3, size))[1 : radius**2 + 1]
    shells = np.arange(1, len(counts) + 1)
    factor = -pi / (alpha**2 * box**3)
    coeff = factor * counts * radial_integral(scale * shells, np.array([(alpha * h) ** 2]))[0]
    return float(coeff.sum()), float(coeff @ shells * (2 * pi / box) ** 2 / 3)


def tail_mean(box: float, alpha: float, cutoff: float, h: float) -> float:
    """Mean potential removed by tapering the tiny screened tail to zero."""
    from scipy.integrate import quad

    end = alpha * cutoff
    start = 0.9 * end
    z = (alpha * h) ** 2

    def tail(u: float) -> float:
        q = sqrt(u * u + z)
        t = min(1.0, (u - start) / (end - start))
        return u * u * erfc(q) / q * (t**4 * (35 - 84 * t + 70 * t * t - 20 * t**3))

    inner = quad(tail, start, end, epsabs=1.0e-17)[0]
    outer = quad(tail, end, np.inf, epsabs=1.0e-17)[0]
    return 4 * pi / (box**3 * alpha**2) * (inner + outer)


class Neighbours:
    """Fixed screened sources shared by the parent and the finer patch."""

    def __init__(
        self,
        gravity: Gravity,
        box: float,
        alpha: float,
        cutoff: float,
        threads: int,
        weights: np.ndarray | None = None,
        *,
        positions: np.ndarray | None = None,
    ):
        self.threads = threads
        self._cells = require_native_symbol("GravityCells")(
            gravity.pos if positions is None else positions,
            gravity.mass,
            gravity.softening,
            gravity.tree_options.kernel.value,
            box,
            alpha,
            cutoff,
            weights,
        )
        self.cells_per_axis = self._cells.cells_per_axis

    def evaluate(
        self, targets: Targets, tidal: bool, weights: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self._cells.evaluate(targets.points, targets.rows, targets.lengths, self.threads, tidal, weights)
