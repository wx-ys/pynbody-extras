"""Separable constrained least squares and full nonlinear residual fitting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.optimize import least_squares, lsq_linear

from pynbodyext.util._integers import as_integer

from . import _projection
from ._grid import Grid
from ._model import by_band, geometry

if TYPE_CHECKING:
    from collections.abc import Callable

    from ._data import Band
    from ._model import Component
    from ._parameters import Parameters


def _bounded(matrix: np.ndarray, target: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Scale columns before solving, including for unconstrained sky slopes."""
    norms = np.linalg.norm(matrix, axis=0)
    norms[norms == 0] = 1
    a = matrix / norms
    b = float(np.max(np.abs(target))) or 1
    left, right = lo * norms / b, hi * norms / b
    x = np.linalg.lstsq(a, target / b, rcond=None)[0]
    if (x < left).any() or (x > right).any():
        solution = lsq_linear(a, target / b, bounds=(left, right), method="bvls")
        if not solution.success:
            raise np.linalg.LinAlgError(f"Linear photometric fit failed: {solution.message}")
        x = solution.x
    return np.clip(x * b / norms, lo, hi)


def _sky(band: Band, names: dict[str, str]) -> dict[str, np.ndarray]:
    x, y = band.grid.centres
    terms = {}
    for field, value in (("level", 1.0), ("dx", x - (x[0] + x[-1]) / 2), ("dy", y[:, None] - (y[0] + y[-1]) / 2)):
        name = by_band("sky." + field, band.name)
        if name in names:
            terms[name] = np.broadcast_to(value, band.image.shape)
    return terms


class Problem:
    """Per-fit template cache, bounded to two recent geometries per component and band."""

    def __init__(
        self, bands: list[Band], parts: list[Component], params: Parameters, *, accelerated: bool = False
    ) -> None:
        self.accelerated = accelerated
        self.bands, self.parts, self.params = bands, parts, params
        self.cache: dict[str, dict[tuple[float, ...], dict[str, np.ndarray]]] = {}
        # Bands with the same normalized response can also share a convolution.
        self.response = {}
        groups: dict[int, dict[str, Grid]] = {}
        keys: dict[tuple[int, tuple[int, ...], bytes] | None, str] = {}
        for b in bands:
            kernel, sampling = b.grid.kernel, b.grid.psf_oversample
            key = (sampling, kernel.shape, kernel.tobytes()) if kernel is not None else None
            owner = keys.setdefault(key, b.name)
            self.response[b.name] = owner
            groups.setdefault(sampling, {})[owner] = b.grid
        if accelerated:
            for group in groups.values():
                group.update({key: grid.prepared() for key, grid in group.items()})
        self.detectors = [(Grid.covering(list(group.values())), group) for group in groups.values()]
        self.sky = {b.name: _sky(b, params.roots) for b in bands}
        self.index = {name: i for i, name in enumerate(params.names)}
        self.n = sum(len(band.data) for band in bands)
        self.rows = sum(len(b.data) if b.noise is None else b.noise.rows for b in bands)

    def render(self, part: Component, coords: dict[str, float]) -> dict[str, np.ndarray]:
        images = {}
        for support, group in self.detectors:
            source = part.template(support, coords)
            images.update({name: grid.observe(source) for name, grid in group.items()})
        return images

    def templates(self, part: Component, coords: dict[str, float]) -> dict[str, np.ndarray]:
        cache = self.cache.setdefault(part.name, {})
        key = tuple(coords.values())
        if key not in cache:
            if len(cache) == 2:
                del cache[next(iter(cache))]
            cache[key] = self.render(part, coords)
        else:
            cache[key] = cache.pop(key)
        return cache[key]

    def basis(self, band: Band, values: dict[str, float]) -> dict[str, np.ndarray]:
        images = self.sky[band.name].copy()
        for part in self.parts:
            templates = self.templates(part, geometry(part, values))
            images[by_band(part.name + ".flux", band.name)] = templates[self.response[band.name]]
        return images

    def _predict(self, band: Band, x: np.ndarray, values: dict[str, float], project: bool) -> np.ndarray:
        model = band.background[band.valid]
        columns: dict[int, np.ndarray] = {}
        for name, basis in self.basis(band, values).items():
            key = self.params.roots[name]
            if project and key in self.index:
                j = self.index[key]
                vector = basis[band.valid] * self.params.scale[j]
                columns[j] = columns[j] + vector if j in columns else vector
            else:
                model += basis[band.valid] * values[name]
        if columns:
            ids = list(columns)
            matrix = np.column_stack(list(columns.values()))
            target = band.data - model
            a = band.whiten(matrix)
            b = band.whiten(target)
            x[ids] = _bounded(a, b, self.params.low[ids], self.params.high[ids])
            model += np.einsum("ij,j->i", matrix, x[ids])
        return model

    def evaluate(self, x: np.ndarray, *, project: bool = False, raw: bool = False) -> np.ndarray:
        """Update eliminated coefficients in-place only on a projected call."""
        values = self.params.expand(x)
        vectors = []
        for band in self.bands:
            pred = self._predict(band, x, values, project)
            vectors.append(pred if raw else band.residual(pred))
        return np.concatenate(vectors)


@dataclass(frozen=True)
class Solution:
    x: np.ndarray
    success: bool
    score: float
    backend: str
    trials: tuple[dict[str, Any], ...]
    best: int


def _optimize(
    problem: Problem, start: np.ndarray, projected: bool, solver: Callable[..., Any], max_nfev: int
) -> tuple[np.ndarray, dict[str, Any]]:
    p = problem.params
    active = ~p.linear if projected else np.ones_like(p.linear)
    x = start.copy()
    objective = problem.bands[0].objective
    normalization = 1.0
    if objective == "linear":
        normalization = max(float(np.max(abs(b.data - b.background[b.valid]))) for b in problem.bands) or 1.0

    last_residual: np.ndarray | None = None

    def residual(z: np.ndarray) -> np.ndarray:
        nonlocal last_residual
        x[active] = z
        values = problem.evaluate(x, project=projected)
        if problem.accelerated:
            last_residual = values
        return values / normalization

    def jacobian(z: np.ndarray) -> np.ndarray:
        nonlocal last_residual
        # The residual evaluation also stored the optimal fluxes in x.
        # Any other point requires a fresh bounded solve.
        previous = last_residual if np.array_equal(x[active], z) else None
        last_residual = None
        x[active] = z
        return _projection.projected(problem, x, previous) / normalization

    if active.any():
        lower, upper = p.low[active], p.high[active]
        # Reconstructing world coordinates can round away a forward
        # difference entirely. Use wider central differences when rounding
        # would cost more than 1% of a nominal step on the detector.
        step = np.sqrt(np.finfo(float).eps) * p.scale[active]
        if problem.accelerated:
            fit = solver(residual, start[active], bounds=(lower, upper), max_nfev=max_nfev, jac=jacobian)
        elif solver is least_squares and np.any(np.spacing(abs(p.origin[active])) > 0.01 * step):
            fit = solver(residual, start[active], bounds=(lower, upper), max_nfev=max_nfev, jac="3-point")
        else:
            fit = solver(residual, start[active], bounds=(lower, upper), max_nfev=max_nfev)
        z = np.asarray(fit.x, dtype=float)
        if z.shape != lower.shape or not np.all(np.isfinite(z)) or np.any(z < lower) or np.any(z > upper):
            raise ValueError("The optimizer returned invalid coordinates.")
        x[active] = z
        ok, message, nfev = bool(fit.success), str(fit.message), int(fit.nfev)
    else:
        ok, message, nfev = True, "No nonlinear variables.", 1
    r = problem.evaluate(x, project=projected)
    score = float(np.sum(r * r))
    if objective == "poisson":
        data = np.concatenate([b.data for b in problem.bands])
        if np.any((problem.evaluate(x, raw=True) == 0) & (data > 0)):
            ok, message, score = False, "Observed counts outside model support.", np.inf
    return x, {
        "success": bool(ok and np.isfinite(score)),
        "message": message,
        "nfev": nfev,
        "score": score,
        "initial": p.expand(start),
        "params": p.expand(x),
    }


def _attempt(
    problem: Problem, start: np.ndarray, projected: bool, solver: Callable[..., Any], max_nfev: int, *, scan: bool
) -> tuple[np.ndarray, dict[str, Any]]:
    """Keep a failed numerical start without hiding invalid model or solver arguments."""
    try:
        if scan:
            start = _seed_bar(problem, projected)
        return _optimize(problem, start, projected, solver, max_nfev)
    except (np.linalg.LinAlgError, FloatingPointError) as exc:
        values = problem.params.expand(start)
        return start.copy(), {
            "success": False,
            "message": f"{type(exc).__name__}: {exc}",
            "nfev": 0,
            "score": np.inf,
            "initial": values,
            "params": values.copy(),
        }


def _seed_bar(problem: Problem, projected: bool) -> np.ndarray:
    """Try a half-turn of bar directions before local optimization of the preset."""
    p = problem.params
    if "bar.pa" not in p.names:
        return p.start
    i = p.names.index("bar.pa")
    best = p.start
    score = np.inf
    for offset in (0, -90, -67.5, -45, -22.5, 22.5, 45, 67.5):
        trial = p.start.copy()
        trial[i] = np.clip(trial[i] + offset / p.scale[i], p.low[i], p.high[i])
        residual = problem.evaluate(trial, project=projected)
        cost = float(np.sum(residual * residual))
        if cost < score:
            score, best = cost, trial
    return best


def solve(
    problem: Problem, starts: int, seed: int, max_nfev: int, backend: str | Callable[..., Any], seed_bar: bool
) -> Solution:
    starts = as_integer(starts, "starts")
    max_nfev = as_integer(max_nfev, "max_nfev")
    rng = np.random.default_rng(as_integer(seed, "seed", 0))
    can_project = problem.bands[0].objective in ("linear", "gaussian")
    if backend == "auto":
        backend = "projected" if can_project else "joint"
    projected = backend in ("projected", "projected_jacobian")
    if projected and not can_project:
        raise ValueError("Variable projection requires linear or Gaussian residuals.")
    if not callable(backend) and backend != "joint" and not projected:
        raise ValueError("Unknown fitting backend.")
    solver = backend if callable(backend) else least_squares
    results = [
        _attempt(
            problem,
            problem.params.start if i == 0 else problem.params.jitter(rng),
            projected,
            solver,
            max_nfev,
            scan=seed_bar and i == 0,
        )
        for i in range(starts)
    ]
    trials = tuple(t for _, t in results)
    best = min(range(starts), key=lambda i: (not trials[i]["success"], trials[i]["score"]))
    return Solution(
        results[best][0],
        trials[best]["success"],
        trials[best]["score"],
        "custom" if callable(backend) else backend,
        trials,
        best,
    )
