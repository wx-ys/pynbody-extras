"""Local identifiability, multi-start stability and like-for-like inference scores."""

from __future__ import annotations

from hashlib import sha256
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.special import gammaln, xlogy

from pynbodyext.util.arrays import unit_label_for_storage

from ._model import by_band

if TYPE_CHECKING:
    from ._solve import Problem, Solution


def fingerprint(problem: Problem, kind: str) -> str:
    """Identify comparable measurements independently of the component hypothesis."""
    digest = sha256()
    for band in problem.bands:
        im, grid = band.image, band.grid
        units = tuple(map(unit_label_for_storage, (im.x_units, im.y_units, im.units)))
        meta = (
            kind,
            band.name,
            str(band.objective),
            band.softening,
            grid.surface_brightness,
            grid.order,
            units,
            im.x_label,
            im.y_label,
            sorted(im.conversion_context.items()),
        )
        digest.update(repr(meta).encode())
        if band.noise is not None:
            info = band.noise.info
            digest.update(f"{info['method']}:{info['digest']}".encode())
        if grid.psf_oversample > 1:
            digest.update(f"psf_oversample={grid.psf_oversample}".encode())
        for a in (im.x_edges, im.y_edges, band.valid, band.data, band.background, band.sigma, grid.kernel):
            if a is None:
                digest.update(b"none")
            else:
                digest.update(str(a.shape).encode())
                digest.update(np.asarray(a, dtype="<f8").tobytes())
    return digest.hexdigest()


def _likelihood(problem: Problem, result: Solution) -> float | None:
    if problem.bands[0].objective == "gaussian":
        constant = sum(float(np.log(b.sigma).sum()) for b in problem.bands if b.sigma is not None)
        constant += 0.5 * sum(b.noise.logdet for b in problem.bands if b.noise is not None)
        return -0.5 * (result.score + problem.n * np.log(2 * np.pi)) - constant
    if problem.bands[0].objective == "poisson":
        data = np.concatenate([b.data for b in problem.bands])
        # In a very bright pixel the factorial nearly cancels d log d - d.
        # Use the Stirling remainder above 128, where the next term is < 1e-17.
        large = data >= 128
        small = data[~large]
        saturated = np.sum(xlogy(small, small) - small - gammaln(small + 1))
        if np.any(large):
            d = data[large]
            u = 1 / d
            correction = u * (1 / 12 - u**2 * (1 / 360 - u**2 / 1260))
            saturated -= np.sum(0.5 * (np.log(2 * np.pi) + np.log(d)) + correction)
        return float(saturated - 0.5 * result.score)
    return None


def _apertures(problem: Problem, x: np.ndarray) -> dict[str, np.ndarray]:
    values = problem.params.expand(x)
    result = {}
    for band in problem.bands:
        images = problem.basis(band, values)
        keys = [by_band(part.name + ".flux", band.name) for part in problem.parts]
        result[band.name] = np.array([values[k] * band.integrate(images[k]) for k in keys])
    return result


def _jacobian(problem: Problem, x: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Differentiate the full problem, restoring all projected flux columns."""
    if problem.accelerated:
        from ._projection import full

        return full(problem, x)
    p = problem.params
    poisson = problem.bands[0].objective == "poisson"
    j = np.empty((problem.rows, len(x)))
    aperture = {b.name: np.zeros((len(problem.parts), len(x))) for b in problem.bands}
    for i, value in enumerate(x):
        step = np.cbrt(np.finfo(float).eps) * max(1.0, min(10.0, abs(value)))
        left, right = x.copy(), x.copy()
        left[i], right[i] = max(p.low[i], value - step), min(p.high[i], value + step)
        step = right[i] - left[i]
        j[:, i] = (problem.evaluate(right, raw=poisson) - problem.evaluate(left, raw=poisson)) / step
        # Reuse the two cached stencils. Finite fractions depend on shape and
        # position as well as on the fitted amplitudes.
        if len(problem.parts) > 1 and not p.names[i].startswith("sky."):
            a, b = _apertures(problem, right), _apertures(problem, left)
            for name, matrix in aperture.items():
                matrix[:, i] = (a[name] - b[name]) / (step * p.scale[i])
    if poisson:
        mean = problem.evaluate(x, raw=True)
        # Expected Fisher information. A zero mean gives no regular curvature.
        j = np.divide(j, np.sqrt(mean[:, None]), out=np.zeros_like(j), where=mean[:, None] > 0)
    return j, aperture


def _uncertainty(problem: Problem, result: Solution, flags: list[str]) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    p, x = problem.params, result.x
    n = len(x)
    active = (x - p.low < 1e-5) | (p.high - x < 1e-5)
    if np.any(active):
        flags.append("at_bound")
    try:
        j, aperture = _jacobian(problem, x)
        _, singular, vt = np.linalg.svd(j, full_matrices=False)
        if not np.all(np.isfinite(singular)):
            raise FloatingPointError("Nonfinite curvature.")
    except (np.linalg.LinAlgError, FloatingPointError):
        # The objective has already been evaluated. Keep that measurement,
        # but certify no free directions or aperture errors on this draw.
        flags.append("uncertainty_unavailable")
        singular, vt = np.empty(0), np.empty((0, n))
        aperture = {b.name: np.full((len(problem.parts), n), np.nan) for b in problem.bands}
    rank = int(np.count_nonzero(singular > singular.max(initial=0) * 1e-8))
    condition = 1.0 if not n else np.inf
    cov = np.full((n, n), np.nan)
    corr = cov.copy()
    # The diagonal of the null-space projector includes missing right
    # singular vectors when there are fewer pixels than free parameters.
    lost = 1 - np.sum(vt[:rank] ** 2, axis=0)
    unresolved = {k for k, v in zip(p.names, lost, strict=True) if v > 1e-10}
    if rank < n and "uncertainty_unavailable" not in flags:
        flags.append("rank_deficient")
    elif rank:
        condition = float(singular[0] / singular[-1])
        if condition > 1e5:
            flags.append("ill_conditioned")
        transform = p.scale[:, None] * vt.T / singular
        raw = transform @ transform.T
        sd = np.sqrt(np.diag(raw))
        corr = raw / np.outer(sd, sd)
        if np.any(np.abs(np.triu(corr, 1)) > 0.95):
            flags.append("strong_correlation")
        if result.success and problem.n > n and not callable(problem.bands[0].objective):
            cov = raw
            if problem.bands[0].objective in ("linear", "asinh"):
                cov *= result.score / (problem.n - n)
            cov[active, :] = np.nan
            cov[:, active] = np.nan
    errors = dict(zip(p.names, map(float, np.sqrt(np.diag(cov))), strict=True))
    return {
        "rank": rank,
        "condition": condition,
        "covariance": cov,
        "correlation": corr,
        "unidentified": tuple(k for k, root in p.roots.items() if root in unresolved),
        "stderr": {k: errors.get(root, 0.0) for k, root in p.roots.items()},
        "at_bound": tuple(k for k, hit in zip(p.names, active, strict=True) if hit),
    }, aperture


def _stability(problem: Problem, result: Solution, flags: list[str]) -> dict[str, float]:
    p = problem.params
    good = [t for t in result.trials if t["success"]]
    if len(good) < len(result.trials):
        flags.append("failed_start")
    scatter: dict[str, float] = {}
    for name, scale in zip(p.names, p.scale, strict=True):
        if len(good) < 2:
            scatter[name] = np.nan
            continue
        values = np.array([trial["params"][name] for trial in good])
        if name.endswith(".pa"):
            period = 360 if name in p.full_turn else 180
            values = (values - result.trials[result.best]["params"][name] + period / 2) % period - period / 2
        scatter[name] = float(np.std(values, ddof=1))
        if scatter[name] > 0.1 * scale and "start_sensitive" not in flags:
            flags.append("start_sensitive")
    return scatter


def diagnostics(problem: Problem, result: Solution) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    k = len(problem.params.names)
    flags = []
    if not result.success:
        flags.append("not_converged")
    if problem.n <= k:
        flags.append("nonpositive_dof")
    likelihood = _likelihood(problem, result)
    if likelihood is None:
        flags.append("uncalibrated_objective")
    estimates, aperture = _uncertainty(problem, result, flags)
    scatter = _stability(problem, result, flags)
    return {
        **estimates,
        "score": result.score,
        "n_pixels": problem.n,
        "dof": problem.n - k,
        "log_likelihood": likelihood,
        "aic": None if likelihood is None else 2 * (k - likelihood),
        "bic": None if likelihood is None else float(k * np.log(problem.n) - 2 * likelihood),
        "start_scatter": scatter,
        "flags": tuple(flags),
    }, aperture
