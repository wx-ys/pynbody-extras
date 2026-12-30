"""Finite-sample ranks, binomial intervals and missing-outcome bounds."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import TYPE_CHECKING

import numpy as np
from scipy.special import betaincinv

from ._model import number

if TYPE_CHECKING:
    from collections.abc import Iterable


def probability(value: float, name: str) -> float:
    p = number(value, name)
    if not 0 < p < 1:
        raise ValueError(f"{name} must be strictly between zero and one.")
    return p


def _binomial(successes: int, n: int, confidence: float) -> tuple[float, float]:
    """Equal-tailed Clopper-Pearson endpoints, including both extremes."""
    tail = (1 - confidence) / 2
    lower = float(betaincinv(successes, n - successes + 1, tail)) if successes else 0.0
    upper = float(betaincinv(successes + 1, n - successes, 1 - tail)) if successes < n else 1.0
    return lower, upper


@dataclass(frozen=True)
class Rate:
    """Count an event, its complement and unresolved outcomes.

    The point estimate and decided_ci condition on decided draws. Bounds
    assign all unknowns to either extreme. The exact binomial interval ci
    covers both extreme counts on the full denominator for independent draws.

    Notes
    -----
    For parameter coverage, detected counts intervals containing the truth.
    A missing interval contributes to inconclusive.

    Examples
    --------
    >>> import numpy as np
    >>> from pynbodyext.imaging.image import ImageData
    >>> from pynbodyext.imaging.photometry import calibrate
    >>> image = ImageData(np.array([[4.0, 1.0, 1.0]]))
    >>> result = calibrate(
    ...     image,
    ...     {"null": "point", "sky": "point"},
    ...     options={"sky": {"sky": True}},
    ...     fixed={"point.x0": 0.5, "point.y0": 0.5},
    ...     variance=1,
    ...     alpha=0.2,
    ...     train=4,
    ...     draws=3,
    ... )
    >>> r = result.fpr
    >>> assert r.total == r.detected + r.not_detected + r.inconclusive
    """

    detected: int
    not_detected: int
    inconclusive: int
    total: int
    rate: float | None
    bounds: tuple[float, float]
    decided_ci: tuple[float, float]
    ci: tuple[float, float]


def rate(yes: int, no: int, n: int, confidence: float) -> Rate:
    known = yes + no
    lo, hi = yes, n - no
    return Rate(
        yes,
        no,
        n - known,
        n,
        yes / known if known else None,
        (lo / n, hi / n) if n else (0.0, 1.0),
        _binomial(yes, known, confidence),
        (_binomial(lo, n, confidence)[0], _binomial(hi, n, confidence)[1]),
    )


def ordered(sorted_values: np.ndarray, index: int) -> float:
    """One-based order statistic with open ends outside the sample."""
    if index <= 0:
        return -np.inf
    if index > len(sorted_values):
        return np.inf
    return float(sorted_values[index - 1])


class Threshold:
    """Invert an upper-tail Monte Carlo rank test, bracketing missing scores."""

    def __init__(self, scores: Iterable[float | None], alpha: float, confidence: float) -> None:
        from scipy.stats import binom

        all_scores = list(scores)
        n = len(all_scores)
        self.values = np.sort([v for v in all_scores if v is not None])
        self.missing = n - len(self.values)
        self.denominator = n + 1
        allowed = int(Decimal(str(alpha)) * self.denominator)
        self.resolved = allowed > 0
        k = self.denominator - allowed
        self.bounds = (ordered(self.values, k - self.missing), ordered(self.values, k))
        self.value = self.bounds[1] if np.isfinite(self.bounds[1]) else None
        # Pointwise confidence limits for the population (1-alpha) quantile.
        # Include all assignments of the missing statistics.
        tail = (1 - confidence) / 2
        low, high = binom.ppf([tail, 1 - tail], n, 1 - alpha)
        self.ci = (ordered(self.values, int(low) - self.missing), ordered(self.values, int(high) + 1))

    def decide(self, value: float | None) -> str:
        if value is not None and self.resolved:
            if value > self.bounds[1]:
                return "detected"
            if value <= self.bounds[0]:
                return "not_detected"
        return "inconclusive"

    def tail(self, value: float | None) -> tuple[float, float] | None:
        if value is None:
            return None
        at_least = len(self.values) - int(np.searchsorted(self.values, value, side="left"))
        return ((1 + at_least) / self.denominator, (1 + at_least + self.missing) / self.denominator)
