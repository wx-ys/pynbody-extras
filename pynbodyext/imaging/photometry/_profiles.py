"""Radial laws and infinite-plane normalization for projected components."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import exp, gamma, pi, sqrt
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.integrate import quad
from scipy.special import erf, gammainc, gammaincinv, ndtr

from ._quadrature import cumulative, rule

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

Limits = tuple[float, float, float]


@dataclass(frozen=True)
class Law:
    radial: Callable[[Any], Any]
    moment: float
    enclosed: Callable[[np.ndarray], np.ndarray] | None = None
    knots: tuple[float, ...] = ()
    truncated: bool = False


@dataclass(frozen=True)
class Profile:
    """Specify an additional circular radial law for direct rendering or fitting.

    Parameters
    ----------
    radial : callable
        Receive a radius array in common detector units and named numeric shape
        parameters. Return a nonnegative array proportional to surface brightness.
    parameters : mapping
        Map each shape parameter to (initial, minimum, maximum).
    moment : callable, optional
        Return the positive integral of radius times the radial law from zero
        to infinity for the named parameters. Omit to use numerical integration.

    Notes
    -----
    Geometry, flux normalization, sampling and PSF convolution are shared with
    the built-in laws. Supply custom code explicitly in the calling process.

    Examples
    --------
    >>> import numpy as np
    >>> from pynbodyext.imaging.photometry import Profile
    >>> law = Profile(lambda r, s: np.exp(-r / s), {"s": (2, 0.1, 10)}, lambda s: s**2)
    >>> law.moment(s=2)
    4
    """

    radial: Callable[..., Any]
    parameters: Mapping[str, Limits]
    moment: Callable[..., float] | None = None


def definitions(scale: float, minimum: float, maximum: float) -> dict[str, dict[str, Limits]]:
    """Use a major-axis half-light estimate for the starting scales."""

    def length(fraction: float) -> Limits:
        return float(np.clip(fraction * scale, minimum, maximum)), minimum, maximum

    disk = {"h": length(1 / 1.67834699)}
    outer = {"re": length(1), "n": (2.0, 0.2, 12.0)}
    return {
        "sersic": outer,
        "exponential": disk,
        "broken_exponential": {**disk, "h_outer": length(0.35), "rb": length(1.5), "width": length(0.12)},
        "gaussian": {"sigma": length(1 / sqrt(2 * np.log(2)))},
        "ring": {"r0": length(1), "sigma": length(0.15)},
        "ferrers": {"a": length(1.2), "alpha": (1.5, 0.05, 12.0)},
        "lens": {"a": length(1.5)},
        "core_sersic": {**outer, "rb": length(0.15), "gamma": (0.2, 0.0, 1.9), "alpha": (3.0, 0.3, 30.0)},
        "point": {},
    }


def _core(re: float, n: float, rb: float, alpha: float, slope: float) -> Law:
    b = gammaincinv(2 * n, 0.5)
    k = b * (rb / re) ** (1 / n)

    def log_density(t: Any) -> Any:
        z = alpha * t
        return (slope / alpha) * np.logaddexp(0, -z) - k * np.expm1(np.logaddexp(0, z) / (alpha * n))

    # The omitted inner correction is O(exp(alpha*t)*(slope+k/n)/alpha).
    # At the outer boundary the exponential term has fallen by at least e^-140.
    low = (-34 - np.log1p((slope + k / n) / alpha)) / alpha
    high = n * np.log1p(140 / k)
    moment, enclosed = cumulative(log_density, rb, low, high, slope, np.linspace(-8, 8, 257) / alpha)
    return Law(lambda r: np.exp(log_density(np.log(r / rb))), moment, enclosed, (rb,))


@lru_cache(maxsize=32)
def _builtin(name: str, items: tuple[tuple[str, float], ...]) -> Law:
    """Return one evaluator and its first radial moment, before geometry."""
    p = dict(items)
    if name == "exponential":
        h = p["h"]
        return Law(lambda r: np.exp(-r / h), h * h, lambda r: gammainc(2, r / h))
    if name == "sersic":
        re, n = p["re"], p["n"]
        b = gammaincinv(2 * n, 0.5)
        return Law(
            lambda r: np.exp(-b * (r / re) ** (1 / n)),
            re * re * n * gamma(2 * n) / b ** (2 * n),
            lambda r: gammainc(2 * n, b * (r / re) ** (1 / n)),
        )
    if name == "core_sersic":
        return _core(p["re"], p["n"], p["rb"], p["alpha"], p["gamma"])
    if name == "broken_exponential":
        h, h2, rb, width = p["h"], p["h_outer"], p["rb"], p["width"]
        change = width * (1 / h - 1 / h2)
        offset = np.logaddexp(0, -rb / width)

        def log_density(r: Any) -> Any:
            return -r / h + change * (np.logaddexp(0, (r - rb) / width) - offset)

        # Beyond the break the falloff is at least 1/(2*h_outer).
        local = rb + np.linspace(-12, 12, 257) * width
        features = np.log(local[local > 0] / rb)
        low, high = min(0.0, np.log(min(h, h2) / rb)) - 24.0, np.log1p(160 * h2 / rb)
        moment, enclosed = cumulative(lambda t: log_density(rb * np.exp(t)), rb, low, high, 0.0, features)
        return Law(lambda r: np.exp(log_density(r)), moment, enclosed, (rb,))
    if name in ("ferrers", "lens"):
        a, power = p["a"], p.get("alpha", 1.0)
        return Law(
            lambda r: np.maximum(1 - (r / a) ** 2, 0) ** power,
            a * a / (2 * (power + 1)),
            lambda r: 1 - np.maximum(1 - (r / a) ** 2, 0) ** (power + 1),
            (a,),
            truncated=True,
        )
    if name in ("gaussian", "ring"):
        r0, s = p.get("r0", 0.0), p["sigma"]
        moment = s * s * exp(-0.5 * (r0 / s) ** 2) + r0 * s * sqrt(pi / 2) * (1 + erf(r0 / (sqrt(2) * s)))

        def enclosed(r: np.ndarray) -> np.ndarray:
            t = (r - r0) / s
            tail = s * s * np.exp(-0.5 * t * t) + r0 * s * sqrt(2 * pi) * ndtr(-t)
            return 1 - tail / moment

        knots = tuple(r0 + i * s for i in (-8, -4, -2, 0, 2, 4, 8) if r0 + i * s > 0)
        return Law(lambda r: np.exp(-0.5 * ((r - r0) / s) ** 2), moment, enclosed, knots)
    raise ValueError(f"Unknown profile {name!r}.")


def law(name: str, shape: dict[str, float], custom: Profile | None) -> Law:
    if custom is None:
        profile = _builtin(name, tuple(sorted(shape.items())))
    else:

        def radial(r: Any) -> Any:
            values = np.asarray(custom.radial(np.asarray(r), **shape), dtype=float)
            if values.shape != np.shape(r) or np.any(values < 0) or not np.all(np.isfinite(values)):
                raise ValueError("A profile must return a finite nonnegative value per radius.")
            return values

        moment = (
            quad(lambda r: r * float(radial(r)), 0, np.inf, epsabs=0, epsrel=2e-9)[0]
            if custom.moment is None
            else float(custom.moment(**shape))
        )
        profile = Law(radial, moment)
    if not 0 < profile.moment < np.inf:
        raise ValueError(f"Invalid radial normalization for {name}.")
    return profile


Modes = tuple[tuple[int, float, float], ...]


def _modulation(angle: np.ndarray, modes: Modes) -> np.ndarray:
    out = np.ones_like(angle)
    for m, amp, phase in modes:
        out += amp * np.cos(m * (angle - np.deg2rad(phase)))
    return out


def angular_scale(angle: np.ndarray, power: float, modes: Modes) -> np.ndarray:
    """Ratio of generalized radius to Euclidean radius in the scaled plane."""
    stretch = _modulation(angle, modes)
    if power != 2:
        stretch *= (np.abs(np.cos(angle)) ** power + np.abs(np.sin(angle)) ** power) ** (1 / power)
    return stretch


@lru_cache(maxsize=128)
def angular_area(power: float, modes: Modes) -> float:
    """Twice the unit isophote area in the circularized coordinate plane."""
    if not modes:
        return 8 * gamma(1 + 1 / power) ** 2 / gamma(1 + 2 / power)
    # Partition at the axes. Grade each quadrant towards its endpoints
    # to resolve the nonanalytic derivatives of noninteger powers.
    segments = max(8, 4 * max(m for m, _, _ in modes))
    z, w = rule(24)
    phase = (np.arange(segments)[:, None] + z + 0.5) * (pi / segments)
    arc = (pi / 4) * (1 - np.cos(phase))
    theta = np.arange(4)[:, None, None] * (pi / 2) + arc
    jacobian = (pi**2 / (4 * segments)) * np.sin(phase)
    return float(np.sum(w * jacobian / angular_scale(theta, power, modes) ** 2))


def density(
    radial: Callable[[Any], Any], moment: float, q: float, pa: float, boxiness: float, modes: Modes
) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    """Rotate from positive x towards positive y, then normalize to unit flux."""
    c, s = np.cos(np.deg2rad(pa)), np.sin(np.deg2rad(pa))
    power = 2 + boxiness
    norm = q * angular_area(power, modes) * moment

    def evaluate(dx: np.ndarray, dy: np.ndarray) -> np.ndarray:
        x, y = c * dx + s * dy, (c * dy - s * dx) / q
        r = np.sqrt(x * x + y * y) if power == 2 else (np.abs(x) ** power + np.abs(y) ** power) ** (1 / power)
        if modes:
            r *= _modulation(np.arctan2(y, x), modes)
        # A cell containing the origin is integrated separately on open triangles.
        return np.asarray(radial(np.where(r == 0, 1.0, r))) / norm

    return evaluate
