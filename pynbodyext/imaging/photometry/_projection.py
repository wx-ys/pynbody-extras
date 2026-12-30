"""Differentiate separable fits while retaining the existing detector integration."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ._model import by_band, geometry
from ._tangent import Stencil, ellipse

if TYPE_CHECKING:
    from collections.abc import Iterator

    from ._parameters import Parameters
    from ._solve import Problem


def _pair(p: Parameters, x: np.ndarray, i: int, central: bool) -> tuple[float, float]:
    """Choose scaled differences within both bounds, also on translated axes."""
    value = x[i]
    eps = np.finfo(float).eps
    step = np.sqrt(eps) * max(1.0, abs(value))
    if central or np.spacing(abs(p.origin[i])) > 0.01 * step * p.scale[i]:
        wide = np.cbrt(eps) * max(1.0, min(10.0, abs(value)))
        return max(p.low[i], value - wide), min(p.high[i], value + wide)
    # Follow the optimizer's signed two-point stencil. Near a quadrature
    # boundary the opposite direction can lead to a different local fit.
    left, right = value - p.low[i], p.high[i] - value
    backward = value < 0
    if (left if backward else right) < step:
        backward = left > right
    if backward:
        return max(p.low[i], value - step), value
    return value, min(p.high[i], value + step)


def _stencils(problem: Problem, x: np.ndarray, central: bool) -> Iterator[tuple[int, int, dict[str, np.ndarray]]]:
    """Perturb only components that depend on each independent shape coordinate."""
    p = problem.params
    pars = p.expand(x)
    for component, part in enumerate(problem.parts):
        coords = geometry(part, pars)
        indices = {
            key: problem.index[root] for key in coords if (root := p.roots[f"{part.name}.{key}"]) in problem.index
        }
        steps: dict[int, Stencil] = {}
        for i in sorted(set(indices.values())):
            left, right = _pair(p, x, i, central)
            trial = x.copy()
            trial[i] = left
            low = coords if left == x[i] else geometry(part, p.expand(trial))
            trial[i] = right
            high = coords if right == x[i] else geometry(part, p.expand(trial))
            steps[i] = (right - left, low, high)
        if len(problem.detectors) == 1:
            grid, group = problem.detectors[0]
            images = ellipse(grid, part, coords, indices, p.scale, steps)
            if images is not None:
                for i in steps:
                    source = images.pop(i)
                    yield component, i, {key: g.observe(source, derivative=True) for key, g in group.items()}
                continue
        base = problem.templates(part, coords)
        for i, (width, low, high) in steps.items():
            a = base if low is coords else problem.render(part, low)
            b = base if high is coords else problem.render(part, high)
            yield component, i, {key: (b[key] - v) / width for key, v in a.items()}


def _assemble(
    problem: Problem, x: np.ndarray, residual: np.ndarray | None
) -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray]:
    """Restore amplitudes and accumulate the derivative of the normal equations."""
    p = problem.params
    values = p.expand(x)
    jac = np.zeros((problem.rows, len(x)), order="F")
    aperture = {band.name: np.zeros((len(problem.parts), len(x))) for band in problem.bands}
    cross = np.zeros((len(x), len(x)))
    sections = {}
    start = 0
    for band in problem.bands:
        stop = start + (len(band.data) if band.noise is None else band.noise.rows)
        block = sections[band.name] = slice(start, stop)
        start = stop
        basis = problem.basis(band, values)
        for name, template in basis.items():
            index = problem.index.get(p.roots[name])
            if index is not None:
                jac[block, index] += band.whiten(template[band.valid]) * p.scale[index]
        if residual is None:
            for row, part in enumerate(problem.parts):
                key = by_band(part.name + ".flux", band.name)
                index = problem.index.get(p.roots[key])
                if index is not None:
                    aperture[band.name][row, index] = band.integrate(basis[key])

    for row, i, images in _stencils(problem, x, central=residual is None):
        part = problem.parts[row]
        for band in problem.bands:
            block = sections[band.name]
            deriv = images[problem.response[band.name]]
            column = band.whiten(deriv[band.valid])
            key = by_band(part.name + ".flux", band.name)
            jac[block, i] += values[key] * column
            if residual is None:
                aperture[band.name][row, i] = band.integrate(deriv) * values[key] / p.scale[i]
            else:
                index = problem.index.get(p.roots[key])
                if index is not None:
                    cross[index, i] += p.scale[index] * (column @ residual[block])
    return jac, aperture, cross


def full(problem: Problem, x: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Use exact linear columns and centred shape stencils in the full covariance."""
    jac, aperture, _ = _assemble(problem, x, None)
    return jac, aperture


def _bounded_difference(problem: Problem, x: np.ndarray, residual: np.ndarray) -> np.ndarray:
    """Re-solve each perturbed system at an active-set change or rank loss."""
    p = problem.params
    columns = np.flatnonzero(~p.linear)
    jac = np.empty((problem.rows, len(columns)))
    for j, i in enumerate(columns):
        lo, hi = _pair(p, x, int(i), False)
        left, right = x.copy(), x.copy()
        left[i], right[i] = lo, hi
        a = residual if lo == x[i] else problem.evaluate(left, project=True)
        b = residual if hi == x[i] else problem.evaluate(right, project=True)
        jac[:, j] = (b - a) / (hi - lo)
    return jac


def projected(problem: Problem, x: np.ndarray, residual: np.ndarray | None = None) -> np.ndarray:
    """Differentiate the full projected residual, including the nonzero-residual term."""
    p = problem.params
    r = problem.evaluate(x, project=True) if residual is None else residual
    linear = p.linear
    # With a coefficient on a bound the active set can change at this point.
    if np.any(linear & ((x - p.low < 1e-6) | (p.high - x < 1e-6))):
        return _bounded_difference(problem, x, r)
    jac, _, cross = _assemble(problem, x, r)
    if not linear.any():
        return jac
    a = jac[:, linear]
    norms = np.linalg.norm(a, axis=0)
    if np.any(norms == 0) or a.shape[0] < a.shape[1]:
        return _bounded_difference(problem, x, r)
    u, s, vh = np.linalg.svd(a / norms, full_matrices=False)
    if s[-1] <= 1e-8 * s[0]:
        return _bounded_difference(problem, x, r)
    # A^T r = 0, r = A c - b. For a fixed-amplitude derivative G,
    # dr = (I - U U^T) G - U S^-1 V^T (dA^T r).
    fixed = jac[:, ~linear]
    del jac, a
    derivative = cross[np.ix_(linear, ~linear)] / norms[:, None]
    fixed -= u @ (u.T @ fixed + (vh @ derivative) / s[:, None])
    return fixed
