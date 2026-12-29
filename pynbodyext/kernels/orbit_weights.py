"""Nonnegative least squares with exact totals, linear equalities and sparse regularizers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy import linalg, optimize, sparse
from scipy.sparse.linalg import LinearOperator, aslinearoperator

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence


class InfeasibleConstraints(ValueError):
    """The nonnegative cone and the requested exact equations have no common point.

    Notes
    -----
    Check the orbital support and the normalization before relaxing data.

    Examples
    --------
    >>> from pynbodyext.analysis.schwarzschild import InfeasibleConstraints, OrbitConstraint, fit_weights
    >>> try:
    ...     fit_weights(OrbitConstraint([[0]], [1], hard=True))
    ... except InfeasibleConstraints:
    ...     print("unreachable")
    unreachable
    """


def stack(blocks: Sequence[Any], n: int) -> Any:
    """Vertically stack sparse blocks without materializing a streamed operator."""
    if not blocks:
        return sparse.csr_matrix((0, n))
    if len(blocks) == 1:
        return blocks[0].tocsr() if sparse.issparse(blocks[0]) else blocks[0]
    if all(sparse.issparse(a) for a in blocks):
        return sparse.vstack(blocks, format="csr")
    stops = np.cumsum([a.shape[0] for a in blocks])

    def forward(x: np.ndarray) -> np.ndarray:
        return np.concatenate([a @ x.ravel() for a in blocks])

    def transpose(y: np.ndarray) -> np.ndarray:
        out = np.zeros(n)
        for a, part in zip(blocks, np.split(y.ravel(), stops[:-1]), strict=True):
            out += a.T @ part
        return out

    return LinearOperator((int(stops[-1]), n), matvec=forward, rmatvec=transpose, dtype=float)


def multiply(a: Any, b: Any) -> Any:
    """Compose a sparse matrix or operator with another linear transformation."""
    if sparse.issparse(a) and sparse.issparse(b):
        return (a @ b).tocsr()
    return aslinearoperator(a) @ aslinearoperator(b)


def whiten(
    matrix: Any, target: np.ndarray, error: np.ndarray | None, covariance: np.ndarray | None
) -> tuple[Any, np.ndarray]:
    """Apply inverse standard deviations or a triangular whitening transform."""
    if error is not None:
        if np.all(error == 1):
            return matrix, target
        if sparse.issparse(matrix) and np.all(error == error[0]):
            return matrix * (1.0 / error[0]), target / error
        return multiply(sparse.diags(1 / error), matrix), target / error
    if covariance is None:
        return matrix, target
    factor = linalg.cholesky(covariance, lower=True)

    def solve(y: np.ndarray) -> np.ndarray:
        return linalg.solve_triangular(factor, y, lower=True)

    def adjoint(y: np.ndarray) -> np.ndarray:
        return linalg.solve_triangular(factor, y, trans="T", lower=True)

    if sparse.issparse(matrix) and np.prod(matrix.shape) <= 2_000_000:
        return sparse.csr_matrix(solve(matrix.toarray())), solve(target)
    whitening = LinearOperator(factor.shape, matvec=solve, rmatvec=adjoint, dtype=float)
    return multiply(whitening, matrix), solve(target)


def bundles(valid: np.ndarray, groups: np.ndarray | None) -> Any:
    """Expand each free mass equally among all members of one complete eligible bundle."""
    if groups is None:
        rows = np.flatnonzero(valid)
        return sparse.csr_matrix((np.ones(len(rows)), (rows, np.arange(len(rows)))), shape=(len(valid), len(rows)))
    labels = np.asarray(groups)
    if labels.shape != valid.shape or labels.dtype.kind not in "iu" or np.ma.is_masked(groups):
        raise ValueError("Supply one integer bundle label per orbit.")
    _, index, counts = np.unique(labels, return_inverse=True, return_counts=True)
    index = index.ravel()
    ok = np.ones(len(counts), dtype=bool)
    ok[index[~valid]] = False
    expansion = sparse.csr_matrix((1 / counts[index], (np.arange(len(valid)), index)), shape=(len(valid), len(counts)))
    return expansion[:, ok]


@dataclass(frozen=True)
class WeightProblem:
    """A nonnegative linear least-squares problem in independent bundle masses.

    Attributes
    ----------
    matrix, target : matrix or LinearOperator and ndarray
        Whitened data rows followed by the square-root weighted penalty.
    equality, rhs : sparse matrix and ndarray
        Exact equalities on the same unknowns. The objective is
        ||matrix @ x - target||² subject to equality @ x = rhs and x >= 0.
    tolerance, max_iter : float and int
        Requested stopping tolerance and iteration budget.

    Notes
    -----
    Custom solvers receive independent masses, before expansion to the
    original orbit order. The caller checks nonnegativity and equalities.

    Examples
    --------
    >>> from pynbodyext.analysis.schwarzschild import OrbitConstraint, fit_weights
    >>> data = OrbitConstraint([[1.0, 1.0]], [2.0])
    >>> fit = fit_weights(data)
    >>> def equal(problem):
    ...     return [1.0, 1.0]
    >>> assert fit_weights(data, solver=equal, solver_id="equal-v1").chi2 == 0
    """

    matrix: Any
    target: np.ndarray
    equality: Any
    rhs: np.ndarray
    tolerance: float
    max_iter: int


def _simplex(vector: np.ndarray, c: np.ndarray, total: float) -> np.ndarray:
    """Euclidean projection on x >= 0, c.x = total for strictly positive c."""
    if total == 0:
        return np.zeros_like(vector)
    key = vector / c
    order = np.argsort(key)[::-1]
    weight = c[order]
    shift = (np.cumsum(vector[order] * weight) - total) / np.cumsum(weight**2)
    count = np.count_nonzero(key[order] > shift)
    return np.maximum(vector - shift[max(0, count - 1)] * c, 0.0)


def _total(problem: WeightProblem) -> tuple[np.ndarray, float] | None:
    if len(problem.rhs) != 1:
        return None
    c = problem.equality.toarray().ravel()
    if np.any(c <= 0):
        return None
    scale = c.max()
    total = float(problem.rhs[0]) / scale
    if total < 0:
        raise InfeasibleConstraints("A positive total row has a negative target.")
    return c / scale, total


def _projected(problem: WeightProblem, total: tuple[np.ndarray, float] | None) -> tuple[np.ndarray, int]:
    """Accelerated projected gradient with a quadratic curvature check and adaptive restart."""
    a, b = problem.matrix, problem.target
    n = a.shape[1]
    if total is None and len(problem.rhs):
        raise ValueError("The projected solver supports one strictly positive total row or no equality.")

    def project(x: np.ndarray) -> np.ndarray:
        return np.maximum(x, 0.0) if total is None else _simplex(x, *total)

    x = np.zeros(n) if total is None else np.full(n, total[1] / total[0].sum())
    y = x.copy()
    momentum = 1.0
    # A constant probe is in the null space of differences and some signed
    # moments. Probe a reproducible generic direction, then backtrack on
    # actual displacements. A unit fallback alone breaks scale invariance.
    direction = np.random.default_rng(0).normal(size=n)
    probe = a @ (direction / np.linalg.norm(direction))
    curvature = float(probe @ probe) or 1.0
    for step in range(1, problem.max_iter + 1):
        gradient = a.T @ (a @ y - b)
        if total is not None:
            c = total[0]
            gradient -= c * ((gradient @ c) / (c @ c))
        curvature *= 0.9
        for _ in range(128):
            trial = project(y - gradient / curvature)
            delta = trial - y
            change = a @ delta
            if change @ change <= curvature * (delta @ delta) * (1 + 1e-12):
                break
            curvature *= 2
        else:
            raise RuntimeError("Failed to bound the least-squares curvature.")
        movement = trial - x
        if max(np.linalg.norm(delta), np.linalg.norm(movement)) <= problem.tolerance * max(
            np.linalg.norm(trial), np.finfo(float).tiny
        ):
            return trial, step
        updated = (1 + np.sqrt(1 + 4 * momentum**2)) / 2
        if delta @ movement < 0:
            updated = momentum = 1.0
        x, y = trial, trial + ((momentum - 1) / updated) * movement
        momentum = updated
    raise RuntimeError(f"Projected solver did not converge in {problem.max_iter} iterations.")


def _lp_rows(matrix: Any, target: np.ndarray) -> tuple[Any, np.ndarray]:
    """Scale each row in mass-fraction coordinates before absolute LP tolerances apply."""
    peak = abs(matrix).max(axis=1).toarray().ravel()
    scale = np.maximum(peak, np.abs(target))
    scale[scale == 0] = 1.0
    return (sparse.diags(1 / scale) @ matrix).tocsr(), target / scale


def linear_program(
    cost: np.ndarray, equality: Any, rhs: np.ndarray, upper: Any = None, limit: np.ndarray | None = None
) -> np.ndarray:
    """Solve a dimensionless nonnegative LP and verify the returned witness."""
    equality, rhs = _lp_rows(equality, rhs)
    if upper is not None and limit is not None:
        upper, limit = _lp_rows(upper, limit)
    result = optimize.linprog(
        cost,
        A_ub=upper,
        b_ub=limit,
        A_eq=equality,
        b_eq=rhs,
        bounds=(0, None),
        method="highs",
        options={"primal_feasibility_tolerance": 1.0e-10, "dual_feasibility_tolerance": 1.0e-10},
    )
    if result.status == 2:
        raise InfeasibleConstraints("Incompatible constraints have no feasible nonnegative solution.")
    if not result.success:
        raise RuntimeError(f"Linear program failed: {result.message}")
    x = np.maximum(0.0, result.x)
    if (
        not np.isfinite(x).all()
        or np.any(result.x < -1.0e-9)
        or np.any(np.abs(equality @ x - rhs) > 1.0e-9)
        or (upper is not None and limit is not None and np.any(upper @ x - limit > 1.0e-9))
    ):
        raise RuntimeError("Linear program returned an invalid feasibility witness.")
    return x


def _equalities(problem: WeightProblem) -> tuple[np.ndarray, int]:
    """Certify feasibility, then use independent, scaled equality rows in a small dense QP."""
    a, b, e, d = problem.matrix, problem.target, problem.equality, problem.rhs
    n = e.shape[1]
    peak = np.asarray(abs(e).max(axis=1).toarray()).ravel()
    if np.any((peak == 0) & (d != 0)):
        raise InfeasibleConstraints("An uncovered hard row requires nonzero mass.")
    keep = peak > 0
    if not keep.any():
        return _projected(WeightProblem(a, b, e[:0], d[:0], problem.tolerance, problem.max_iter), None)
    scale = float(np.max(np.abs(d[keep]) / peak[keep]))
    if not scale:
        # A homogeneous equality sets no mass scale.
        response = np.linalg.norm(a @ np.random.default_rng(0).normal(size=n))
        scale = float(np.linalg.norm(b) / response) if response and b.any() else 1.0
    matrix = (sparse.diags(1 / peak[keep]) @ e[keep]).tocsr()
    target = d[keep] / peak[keep] / scale
    # An arbitrary feasible vertex can put all the light in a very faint
    # column. Its huge mass would also scale the objective nearly to zero
    # and trigger premature SLSQP convergence. Prefer a small feasible mass
    # for the starting point only. The fitted objective is unchanged.
    x0 = linear_program(np.ones(n) if len(b) else np.zeros(n), matrix, target)
    if not len(b):
        return x0 * scale, 0
    if n > 2048 or np.prod(matrix.shape) > 8_000_000:
        raise ValueError("Many hard equations require a custom sparse equality solver at this size.")
    dense = matrix.toarray()
    _, r, pivot = linalg.qr(dense.T, mode="economic", pivoting=True)
    rank = np.count_nonzero(np.abs(np.diag(r)) > np.finfo(float).eps * max(dense.shape) * abs(r[0, 0]))
    if rank == n:
        return x0 * scale, 0
    rows = pivot[:rank]
    constraint = optimize.LinearConstraint(dense[rows], target[rows], target[rows])
    norm = max(np.linalg.norm(a @ (x0 * scale)), np.linalg.norm(b)) or 1.0

    def objective(x: np.ndarray) -> tuple[float, np.ndarray]:
        residual = (a @ (x * scale) - b) / norm
        return 0.5 * float(residual @ residual), (scale / norm) * (a.T @ residual)

    solution = optimize.minimize(
        objective,
        x0,
        jac=True,
        method="SLSQP",
        constraints=constraint,
        bounds=optimize.Bounds(0, np.inf),
        options={"maxiter": problem.max_iter, "ftol": max(1e-14, problem.tolerance**2)},
    )
    if not solution.success:
        raise RuntimeError(f"Equality-constrained optimizer failed: {solution.message}")
    return solution.x * scale, int(solution.nit)


def solve(problem: WeightProblem, solver: str | Callable[[WeightProblem], Any]) -> tuple[np.ndarray, str, int | None]:
    """Choose a bounded solver and independently verify all returned hard constraints."""
    a, b, e, d = problem.matrix, problem.target, problem.equality, problem.rhs
    if not a.shape[1]:
        raise InfeasibleConstraints("No eligible orbit bundles.")
    total = _total(problem)
    method = solver
    if method == "auto":
        if len(d):
            method = "projected" if total is not None else "slsqp"
        elif sparse.issparse(a) and np.prod(a.shape) <= 2_000_000 and a.shape[1] <= 512:
            method = "nnls"
        else:
            method = "projected"
    iterations = None
    if callable(method):
        weights = method(problem)
        method = "custom"
    elif method == "nnls":
        if len(d) or not sparse.issparse(a) or np.prod(a.shape) > 8_000_000:
            raise ValueError("NNLS needs a small materialized system without hard constraints.")
        # Remove the physical scale before calling a dense solver with
        # absolute floating point tests.
        scale = float(np.max(np.abs(a.data), initial=0)) or 1.0
        mass = float(np.max(np.abs(b), initial=0)) or 1.0
        weights, _ = optimize.nnls(a.toarray() / scale, b / mass, maxiter=problem.max_iter)
        weights *= mass / scale
    elif method == "projected":
        weights, iterations = _projected(problem, total)
    elif method == "slsqp":
        weights, iterations = _equalities(problem) if len(d) else _projected(problem, None)
    else:
        raise ValueError("Use auto, nnls, projected, slsqp or a solver callback.")
    x = np.asarray(weights)
    if (
        np.ma.is_masked(weights)
        or x.shape != (a.shape[1],)
        or x.dtype.kind not in "iuf"
        or not np.isfinite(x).all()
        or np.any(x < 0)
    ):
        raise ValueError("Solver must return one finite nonnegative mass per independent bundle.")
    residual = np.abs(e @ x - d)
    margin = np.abs(d) + abs(e) @ x
    if not np.isfinite(margin).all() or np.any(
        residual > 1e-8 * margin + 64 * np.finfo(float).eps * np.maximum(1.0, margin)
    ):
        raise RuntimeError("Optimizer returned weights violating hard constraints.")
    return x.astype(float), method, iterations
