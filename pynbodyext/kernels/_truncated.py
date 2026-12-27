"""Fit a truncated Einasto component and an outer term to spherical shell averages."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares


@dataclass(frozen=True)
class TruncatedFit:
    """Optimized parameters, predictions and support checks for a single profile."""

    coefficients: np.ndarray
    density: np.ndarray
    rms: float
    constrained: bool


class TruncatedProfile:
    """Work in log radius and integrate density over each shell before fitting."""

    def __init__(
        self, lower: np.ndarray, upper: np.ndarray, effective: np.ndarray, alpha: float, beta: float, background: float
    ) -> None:
        self.alpha, self.beta, self.background = alpha, beta, background
        lo, hi = np.log(lower), np.log(upper)
        self.edges = (lo[0], hi[-1])
        self.pivot = 0.5 * (lo[0] + hi[-1])
        self.centers = (hi + lo) / 2
        # dV is proportional to exp(3 log r) d log r. Normalize within each shell.
        nodes, weights = np.polynomial.legendre.leggauss(12)
        self.x = self.centers[:, None] + (hi - lo)[:, None] * nodes / 2
        self.weights = weights * np.exp(3 * (self.x - hi[:, None]))
        self.weights /= self.weights.sum(axis=1, keepdims=True)
        # A 0.1 floor in natural log density limits leverage from rich inner shells.
        self.precision = 1 / np.sqrt(0.1**2 + 1 / effective)

    def _terms(self, x: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        # Absorb (r_s/r_t)^beta / beta in the inner log amplitude. This avoids
        # a large positive exponent when a trial step puts r_s beyond r_t.
        scale = np.exp(self.alpha * (x - p[1]))
        truncation = np.exp(self.beta * (x - p[2]))
        inner = np.exp(p[0] - 2 / self.alpha * (scale - 1) - truncation / self.beta)
        outer = np.exp(p[3] - p[4] * (x - self.pivot))
        return inner, outer, scale, truncation

    def slope(self, x: np.ndarray, p: np.ndarray) -> np.ndarray:
        """Differentiate the continuous total density with respect to log radius."""
        inner, outer, scale, truncation = self._terms(x, p)
        return -(inner * (2 * scale + truncation) + outer * p[4]) / (inner + outer + self.background)

    def parameters(self, p: np.ndarray) -> dict[str, float]:
        """Undo the amplitude reparameterization at the fitted scale radius."""
        return {
            "rho_s": float(np.exp(p[0] - np.exp(self.beta * (p[1] - p[2])) / self.beta)),
            "r_s": float(np.exp(p[1])),
            "r_t": float(np.exp(p[2])),
            "alpha": self.alpha,
            "beta": self.beta,
            "pivot": float(np.exp(self.pivot)),
            "outer_amplitude": float(np.exp(p[3])),
            "s": float(p[4]),
            "background": self.background,
        }

    def fit(self, density: np.ndarray, start: np.ndarray | None = None) -> TruncatedFit | None:
        """Minimize robust log-density residuals with the shell-integrated Jacobian."""
        observed = np.log(density)
        lo, hi = self.edges
        bounds = (
            np.array([observed.min() - 20, lo - 2, lo, observed.min() - 20, 0.05]),
            np.array([observed.max() + 20, hi, hi, observed.max() + 20, 4.0]),
        )

        def prediction(p: np.ndarray) -> np.ndarray:
            inner, outer, _, _ = self._terms(self.x, p)
            return np.sum(self.weights * (inner + outer), axis=1) + self.background

        def residual(p: np.ndarray) -> np.ndarray:
            return (np.log(prediction(p)) - observed) * self.precision

        def jacobian(p: np.ndarray) -> np.ndarray:
            inner, outer, scale, truncation = self._terms(self.x, p)
            terms = (inner, 2 * scale * inner, truncation * inner, outer, (self.pivot - self.x) * outer)
            matrix = np.column_stack([np.sum(self.weights * term, axis=1) for term in terms])
            return matrix * (self.precision / (matrix[:, 0] + matrix[:, 3] + self.background))[:, None]

        starts = []
        if start is None:
            # Try several transition radii without imposing where the slope must turn.
            for fraction in (0.55, 0.75, 0.9):
                rt = lo + fraction * (hi - lo)
                rs = max(lo, rt - np.log(5))
                amp = np.interp(rs, self.centers, observed)
                outer = np.log(max(density[-1] - self.background, density[-1] * 0.01))
                starts.append(np.array([amp, rs, rt, outer + 1.5 * (self.centers[-1] - self.pivot), 1.5]))
        else:
            starts.append(start)
        best = None
        for guess in starts:
            solution = least_squares(
                residual, np.clip(guess, *bounds), jac=jacobian, loss="soft_l1", bounds=bounds, max_nfev=300
            )
            if solution.success and (best is None or solution.cost < best.cost):
                best = solution
        if best is None:
            return None
        p = best.x
        model = prediction(p)
        rms = float(np.sqrt(np.mean((np.log(model) - observed) ** 2)))
        constrained = bool(
            not np.any(best.active_mask)
            and p[1] < p[2]
            and self.centers[0] < p[2] < self.centers[-1]
            and np.linalg.cond(best.jac) < 1e8
        )
        return TruncatedFit(p, model, rms, constrained)
