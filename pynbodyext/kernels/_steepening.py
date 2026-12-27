"""Locate interior slope minima without differentiating across unsupported shells."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.optimize import minimize_scalar

from ._truncated import TruncatedProfile

# Tolerate a few rounding steps when physical endpoints are computed via log/exp.
_EDGE_RTOL = 8 * np.finfo(float).eps

if TYPE_CHECKING:
    from collections.abc import Callable


def _support(
    lower: np.ndarray, upper: np.ndarray, mask: np.ndarray, search: tuple[float, float] | None
) -> slice | None:
    """Find the continuous run containing the entire requested interval."""
    if search is None:
        used = np.flatnonzero(mask)
    else:
        # Rounding a limit onto a neighbouring shell must not require
        # support on the other side of a shared boundary.
        used = np.flatnonzero((upper > search[0] * (1 + _EDGE_RTOL)) & (lower < search[1] * (1 - _EDGE_RTOL)))
        if (
            not len(used)
            or lower[used[0]] > search[0] * (1 + _EDGE_RTOL)
            or upper[used[-1]] < search[1] * (1 - _EDGE_RTOL)
        ):
            return None
    start, end = int(used[0]), int(used[-1])
    joined = (upper[:-1] == lower[1:]) & mask[1:] & mask[:-1]
    if not mask[start] or not joined[start:end].all():
        return None
    while start and joined[start - 1]:
        start -= 1
    while end < len(joined) and joined[end]:
        end += 1
    return slice(start, end + 1)


def _derivative(x: np.ndarray, window: int) -> np.ndarray:
    """Local cubic derivative weights on an irregular logarithmic mesh."""
    dx = sliding_window_view(x, window) - x[window // 2 : -(window // 2), None]
    span = np.max(np.abs(dx), axis=1)
    matrix = (dx / span[:, None])[:, :, None] ** np.arange(4)
    return np.linalg.pinv(matrix)[:, 1] / span[:, None]


def _log_sinhc(x: np.ndarray) -> np.ndarray:
    """Evaluate log(sinh(x)/x) including the removable singularity at zero."""
    t = np.abs(x)
    safe = np.where(t < 1e-3, 1.0, t)
    large = safe + np.log(-np.expm1(-2 * safe) / (2 * safe))
    return np.where(t < 1e-3, t**2 * (1 / 6 - t**2 / 180), large)


def _centred_logs(values: np.ndarray, widths: np.ndarray, span: np.ndarray) -> np.ndarray:
    """Undo spherical shell averaging for a reference power law per window."""
    # For log half-width h, a power law r^s has shell mean divided by
    # centre value sinhc((s+3)h)/sinhc(3h). Infer s from the end shells.
    ends = widths[:, [0, -1]]
    volume = _log_sinhc(3 * widths)
    delta = values[:, -1] - values[:, 0] + volume[:, -1] - volume[:, 0]
    slope = delta / span
    for _ in range(12):
        # The end-shell log density ratio increases strictly with s for
        # disjoint shells. Its derivative is their mean log-radius difference.
        q = (slope[:, None] + 3) * ends
        b = _log_sinhc(q)
        z = np.where(np.abs(q) < 1e-3, 1.0, q)
        d = ends * np.where(np.abs(q) < 1e-3, q * (1 / 3 - q**2 / 45), 1 / np.tanh(z) - 1 / z)
        step = (slope * span + b[:, 1] - b[:, 0] - delta) / (span + d[:, 1] - d[:, 0])
        slope -= step
        if np.all(np.abs(step) <= 1e-12 * (1 + np.abs(slope))):
            break
    return values + volume - _log_sinhc((slope[:, None] + 3) * widths)


def _minimum(
    x: np.ndarray, y: np.ndarray, min_depth: float, function: Callable[[float], float] | None = None
) -> tuple[str, float, float, np.ndarray]:
    """Keep all local minima and refine only a globally bracketed valley."""
    candidates = np.flatnonzero((y[1:-1] < y[:-2]) & (y[1:-1] <= y[2:])) + 1
    radii = np.exp(x[candidates])
    j = int(np.argmin(y))
    if np.ptp(y) < max(min_depth, 1e-10):
        return "no_minimum", np.nan, np.nan, np.empty(0)
    if j == 0 or j == len(y) - 1:
        return "edge_minimum", np.nan, np.nan, radii
    if min(y[0], y[-1]) - y[j] < min_depth:
        return "shallow_minimum", np.nan, np.nan, radii
    if function is None:
        dx = x[j - 1 : j + 2] - x[j]
        a, b, c = np.polynomial.polynomial.polyfit(dx, y[j - 1 : j + 2], 2)
        offset = np.clip(-b / (2 * c), dx[0], dx[-1]) if c > 0 else 0.0
        vertex = x[j] + offset
        slope = a + offset * (b + offset * c)
    else:
        optimum = minimize_scalar(function, bounds=(x[j - 1], x[j + 1]), method="bounded", options={"xatol": 1e-10})
        vertex, slope = optimum.x, optimum.fun
    radii[candidates == j] = np.exp(vertex)
    if slope >= 0:
        return "no_minimum", np.nan, np.nan, radii
    return "ok", float(np.exp(vertex)), float(slope), radii


def _local_minimum(
    result: dict[str, Any],
    run: slice,
    x: np.ndarray,
    rho: np.ndarray,
    half_width: np.ndarray,
    search: tuple[float, float] | None,
    window: int,
    min_depth: float,
) -> Callable[[np.ndarray], tuple[float, float]] | None:
    """Reuse cubic derivative weights and the shell geometry when resampling."""
    weights = _derivative(x, window)
    # Equal log widths add the same constant to each point in a window.
    irregular = np.ptp(half_width) > _EDGE_RTOL * (1 + np.max(np.abs(x)))
    widths = sliding_window_view(half_width, window)
    span = x[window - 1 :] - x[: 1 - window]
    h = window // 2
    coordinates = x[h:-h]
    target = np.ones(len(coordinates), dtype=bool)
    if search is not None:
        lo, hi = np.log(search)
        if lo < coordinates[0] - _EDGE_RTOL or hi > coordinates[-1] + _EDGE_RTOL:
            result["status"] = "incomplete_coverage"
            return None
        target = (coordinates >= lo - _EDGE_RTOL) & (coordinates <= hi + _EDGE_RTOL)
    if target.sum() < 3:
        return None

    def local(values: np.ndarray) -> np.ndarray:
        logs = sliding_window_view(np.log(values), window)
        if irregular:
            logs = _centred_logs(logs, widths, span)
        return np.einsum("ij,ij->i", weights, logs)

    slopes = local(rho)
    result["log_slope"][run][h:-h] = slopes
    status, point, slope, candidates = _minimum(coordinates[target], slopes[target], min_depth)

    def measure(values: np.ndarray) -> tuple[float, float]:
        return _minimum(coordinates[target], local(values)[target], min_depth)[1], np.nan

    result.update(status=status, radius=point, slope=slope, candidate_radii=candidates)
    if len(candidates) > 1:
        result["warnings"].append("multiple_minima")
    return measure


def _fitted_minimum(
    result: dict[str, Any],
    run: slice,
    x: np.ndarray,
    rho: np.ndarray,
    search: tuple[float, float] | None,
    model: TruncatedProfile,
    min_depth: float,
) -> Callable[[np.ndarray], tuple[float, float]] | None:
    """Keep the fitted profile even when its slope has no interior minimum."""
    fit = model.fit(rho)
    if fit is None:
        result["status"] = "fit_failed"
        return None
    result["rms_log_density"] = fit.rms
    result["model_density"][run] = fit.density
    result["log_slope"][run] = model.slope(x, fit.coefficients)
    if not fit.constrained:
        result["status"] = "unconstrained_fit"
        return None
    result["parameters"] = model.parameters(fit.coefficients)
    result["r_trunc"] = result["parameters"]["r_t"]
    lo, hi = model.edges if search is None else np.log(search)
    grid = np.linspace(lo, hi, 513)

    def locate(p: np.ndarray) -> tuple[str, float, float, np.ndarray]:
        return _minimum(grid, model.slope(grid, p), min_depth, lambda z: float(model.slope(np.asarray(z), p)))

    status, point, slope, candidates = locate(fit.coefficients)
    start = fit.coefficients

    def measure(values: np.ndarray) -> tuple[float, float]:
        trial = model.fit(values, start)
        if trial is None or not trial.constrained:
            return np.nan, np.nan
        return locate(trial.coefficients)[1], float(np.exp(trial.coefficients[2]))

    result.update(status=status, radius=point, slope=slope, candidate_radii=candidates)
    if len(candidates) > 1:
        result["warnings"].append("multiple_minima")
    return measure


def steepening(
    lower: np.ndarray,
    upper: np.ndarray,
    density: np.ndarray,
    effective: np.ndarray,
    *,
    method: str,
    search: tuple[float, float] | None,
    coverage: tuple[float, float] | None,
    window: int,
    min_effective: float,
    min_depth: float,
    alpha: float,
    beta: float,
    background: float,
    resamples: int,
    seed: int,
) -> dict[str, Any]:
    """Measure spherical density steepening from physical shell edges and mass moments."""
    # Allow rounding of the two mass moments at an inclusive threshold.
    mask = (lower > 0) & np.isfinite(density) & (density > 0) & (effective >= min_effective * (1 - 1e-12))
    warnings = []
    if coverage is None:
        warnings.append("coverage_unverified")
    else:
        mask &= (lower >= coverage[0] * (1 - _EDGE_RTOL)) & (upper <= coverage[1] * (1 + _EDGE_RTOL))
    radius = np.sqrt(lower * upper)
    result: dict[str, Any] = {
        "status": "insufficient_data",
        "warnings": warnings,
        "mask": mask,
        "radius": np.nan,
        "slope": np.nan,
        "r_trunc": np.nan,
        "interval": np.full(2, np.nan),
        "truncation_interval": np.full(2, np.nan),
        "resample_success": 0,
        "truncation_success": 0,
        "log_slope": np.full_like(density, np.nan),
        "model_density": np.full_like(density, np.nan),
        "shell_radius": radius,
        "candidate_radii": np.empty(0),
        "rms_log_density": np.nan,
        "parameters": {},
    }
    minimum = window + 2 if method == "local" else 9
    if mask.sum() < minimum:
        return result
    run = _support(lower, upper, mask, search)
    if run is None:
        result["status"] = "incomplete_coverage"
        return result
    if len(radius[run]) < minimum:
        return result
    x = np.log(radius[run])
    rho = density[run]
    neff = effective[run]
    if method == "local":
        half_width = (np.log(upper[run]) - np.log(lower[run])) / 2
        measure = _local_minimum(result, run, x, rho, half_width, search, window, min_depth)
    else:
        model = TruncatedProfile(lower[run], upper[run], neff, alpha, beta, background)
        measure = _fitted_minimum(result, run, x, rho, search, model, min_depth)
    if not resamples or measure is None or (method == "local" and result["status"] != "ok"):
        return result
    draws = np.empty((resamples, 2))
    rng = np.random.default_rng(seed)
    for i in range(resamples):
        # Independent positive multipliers with fractional variance 1/N_eff.
        draws[i] = measure(rho * rng.gamma(neff, 1.0 / neff))

    # Conditioning on a detectable slope can bias the fitted truncation.
    for column, point, interval, count in (
        (0, "radius", "interval", "resample_success"),
        (1, "r_trunc", "truncation_interval", "truncation_success"),
    ):
        valid = draws[np.isfinite(draws[:, column]), column]
        result[count] = len(valid)
        if np.isfinite(result[point]):
            if len(valid) >= max(2, resamples / 2):
                result[interval] = np.percentile(valid, [16, 84])
            elif "unstable_resampling" not in warnings:
                warnings.append("unstable_resampling")
    return result
