"""Assembly, fitting and feasible population ranges in a supplied orbit basis."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from pynbody.array import SimArray
from scipy import sparse

from pynbodyext.calculate.store.measurements import Measurement
from pynbodyext.kernels.orbit_units import physical
from pynbodyext.kernels.orbit_weights import WeightProblem, bundles, linear_program, multiply, solve, stack, whiten
from pynbodyext.util._integers import as_integer
from pynbodyext.util.arrays import scalar_in_units

from .constraints import OrbitConstraint, matrix_identity
from .diagnostics import OrbitComparison, distribution, identifiability
from .storage import OrbitStorage, signature

if TYPE_CHECKING:
    from collections.abc import Callable

    from .library import OrbitLibrary


@dataclass(frozen=True)
class _System:
    constraints: tuple[OrbitConstraint, ...]
    expansion: Any
    data: Any
    target: np.ndarray
    equality: Any
    rhs: np.ndarray
    identity: str | None


def _assemble(
    constraints: tuple[OrbitConstraint, ...], library: OrbitLibrary | None, total_mass: Any, groups: Any
) -> _System:
    if not constraints and (library is None or total_mass is None):
        raise ValueError("Provide at least one target.")
    if not all(isinstance(c, OrbitConstraint) for c in constraints):
        raise TypeError("Supply OrbitConstraint blocks.")
    n = library.n_columns if library is not None else constraints[0].matrix.shape[1]
    valid = library.valid.copy() if library is not None else np.ones(n, dtype=bool)
    identity = library.signature if library is not None else None
    if total_mass is not None:
        total = scalar_in_units(total_mass, "Msol", "total_mass")
        if total < 0:
            raise ValueError("Total mass must be nonnegative.")
        constraints += (OrbitConstraint(np.ones((1, n)), [total], hard=True, name="total_mass", unit="Msol"),)
    if len({c.name for c in constraints}) != len(constraints):
        raise ValueError("Use distinct constraint names.")
    for c in constraints:
        if c.matrix.shape[1] != n:
            raise ValueError("All constraints need the same orbit columns.")
        if c.library_signature is not None:
            if identity is not None and identity != c.library_signature:
                raise ValueError("Cannot combine targets from different orbit libraries.")
            identity = c.library_signature
        if c.valid is not None:
            valid &= c.valid
    if isinstance(groups, str):
        if groups != "parent" or library is None:
            raise ValueError("groups='parent' requires the original library.")
        groups = library.starts.parent
    expansion = bundles(valid, groups)
    n_free = expansion.shape[1]
    soft, data, exact, rhs = [], [], [], []
    for c in constraints:
        a = multiply(c.matrix, expansion) if n_free != n or groups is not None else c.matrix
        if c.hard:
            if not sparse.issparse(a):
                raise ValueError("Materialize the hard rows. Soft blocks may stream.")
            exact.append(a)
            rhs.append(c.target)
        else:
            design, values = whiten(a, c.target, c.error, c.covariance)
            soft.append(design)
            data.append(values)
    return _System(
        constraints,
        expansion,
        stack(soft, n_free),
        np.concatenate(data) if data else np.empty(0),
        stack(exact, n_free),
        np.concatenate(rhs) if rhs else np.empty(0),
        identity,
    )


def smoothness(pairs: Any, size: int) -> Any:
    """Make a first-difference matrix from explicit neighbours in launch space.

    Parameters
    ----------
    pairs : array-like
        Integer orbit indices of shape (edges, 2). Each row penalizes
        the signed difference of the two weights.
    size : int
        Number of orbit columns before tying or invalidation.

    Returns
    -------
    scipy.sparse.csr_matrix
        A linear operator for the penalty argument of fit_weights.

    Notes
    -----
    Choose neighbours by physical coordinates or the sampling grid.
    Sequential particle IDs need not denote adjacent orbits.

    Examples
    --------
    >>> from pynbodyext.analysis.schwarzschild import smoothness
    >>> (smoothness([[0, 2]], 3) @ [1.0, 0.0, 4.0]).tolist()
    [-3.0]
    """
    n = as_integer(size, "size")
    p = np.asarray(pairs)
    if (
        np.ma.is_masked(pairs)
        or p.ndim != 2
        or p.shape[1] != 2
        or not len(p)
        or p.dtype.kind not in "iu"
        or np.any(p >= n)
        or np.any(p < 0)
        or np.any(p[:, 0] == p[:, 1])
    ):
        raise ValueError("Use distinct, in-range pairs of integer orbit indices.")
    return sparse.csr_matrix(
        (np.tile([1.0, -1.0], len(p)), (np.repeat(np.arange(len(p)), 2), p.ravel())), shape=(len(p), n)
    )


def _penalty(system: _System, strength: float, penalty: Any, prior: Any) -> tuple[Any, np.ndarray, str | None]:
    n = system.expansion.shape[0]
    if not strength:
        if penalty is not None or prior is not None:
            raise ValueError("A penalty or prior requires positive regularization.")
        return sparse.csr_matrix((0, system.expansion.shape[1])), np.empty(0), None
    reference = np.zeros(n) if prior is None else physical(prior, "Msol", "prior")
    if reference.shape != (n,) or np.any(reference < 0):
        raise ValueError("Use one nonnegative prior mass per orbit.")
    if penalty is None:
        p = sparse.eye(n, format="csr")
    else:
        if not sparse.issparse(penalty):
            if np.ma.is_masked(penalty):
                raise ValueError("Invalid masked penalty.")
            penalty = np.asarray(penalty)
        if penalty.dtype.kind not in "iuf" or penalty.ndim != 2 or penalty.shape[1] != n or not penalty.shape[0]:
            raise ValueError("The linear penalty needs one column per orbit.")
        p = sparse.csr_matrix(penalty, dtype=float)
        if not np.isfinite(p.data).all():
            raise ValueError("Use finite penalty coefficients.")
    key = signature(matrix_identity(p) if penalty is not None else "ridge", reference)
    return np.sqrt(strength) * (p @ system.expansion), np.sqrt(strength) * (p @ reference), key


def _residuals(system: _System, weights: np.ndarray) -> tuple[dict[str, Any], float]:
    residuals = {}
    chi2 = 0.0
    for c in system.constraints:
        pred = c.matrix @ weights
        delta = pred - c.target
        normalized = None
        value = None
        if not c.hard:
            if c.covariance is not None:
                normalized = np.linalg.solve(np.linalg.cholesky(c.covariance), delta)
            else:
                normalized = delta if c.error is None else delta / c.error
            value = float(normalized @ normalized)
            chi2 += value
        residuals[c.name] = {
            "target": c.target.copy(),
            "prediction": pred,
            "residual": delta,
            "whitened": normalized,
            "unit": c.unit,
            "hard": c.hard,
            "chi2": value,
            "shape": c.map_shape,
            "index": c.index,
            "source": c.source_signature,
            "signature": c.signature,
        }
    return residuals, chi2


class WeightFit(OrbitStorage, Measurement):
    """One feasible nonnegative solution and its data and regularization costs.

    Attributes
    ----------
    weights : SimArray
        Fitted masses in Msol in original orbit order, including zeros.
    chi2, penalty, objective : float
        Whitened squared residual, scaled penalty and their sum. Without
        observational errors chi2 is a numerical discrepancy only.
    residuals : dict
        Physical predictions and model minus target in each block's own
        units. Whitened residuals live in the covariance transform basis.
    diagnostics : dict
        Unregularized row rank, nullity or bound, column coverage and
        degeneracy diagnostics in independent bundle coordinates.
    solver_check : dict or None
        Termination check and number of correction attempts for the
        built-in projected or SLSQP paths with a soft objective.
    family_fractions : dict
        Mass fractions including unclassified weight, when a library
        was supplied. Candidate labels alone do not establish trapping.

    Notes
    -----
    Even a unique minimum for the chosen regularizer need not recover a
    unique distribution. Neither fitted mass nor a candidate label is an
    assignment of the original stellar particle's mass.

    Examples
    --------
    >>> from pynbodyext.analysis.schwarzschild import OrbitConstraint, fit_weights
    >>> data = OrbitConstraint([[1.0, 1.0]], [2.0])
    >>> fit = fit_weights(data)
    >>> fit.diagnostics["nullity"]
    1
    """

    if TYPE_CHECKING:
        weights: SimArray
        library_signature: str | None
        signature: str
        residuals: dict[str, Any]
        chi2: float
        diagnostics: dict[str, Any]

    def residual_map(self, name: str, field: str = "residual") -> Any:
        """Restore a prediction, target or residual with NaNs outside the fitted mask."""
        if field not in ("target", "prediction", "residual"):
            raise ValueError("Choose target, prediction or residual.")
        block = self.residuals[name]
        data = block[field].copy()
        if block["shape"] is not None:
            out = np.full(block["shape"], np.nan)
            out.flat[block["index"]] = data
            data = out
        return data if block["unit"] == "mixed" else SimArray(data, block["unit"])

    def distribution(
        self, radius_edges: Any, circularity_edges: Any, *, coordinate: str = "circularity"
    ) -> OrbitComparison:
        """Measure a mass histogram with separate outside and unresolved totals."""
        return distribution(self, radius_edges, circularity_edges, coordinate=coordinate)

    def score(self, *constraints: OrbitConstraint) -> float:
        """Evaluate held-out soft data on the same columns without refitting."""
        if not constraints or any(c.hard for c in constraints):
            raise ValueError("Hold out at least one soft constraint.")
        data = _assemble(constraints, None, None, None)
        if data.identity is not None and data.identity != self.library_signature:
            raise ValueError("Validation uses a different orbit library.")
        if data.expansion.shape[0] != len(self.weights):
            raise ValueError("Validation requires the same column count.")
        return _residuals(data, np.asarray(self.weights))[1]


def _evidence(fit: WeightFit, library: OrbitLibrary) -> None:
    for key in ("orbit_index", "family", "circularity", "epsilon", "mean_radius", "reason", "effective_cycles"):
        fit[key] = library[key].copy()
    fit["source_ids"] = None if library.starts.ids is None else library.starts.ids.copy()
    fit["controls"] = library["controls"]
    fit["integration"] = library.integration
    w = np.asarray(fit.weights)
    fit["family_fractions"] = {
        str(label): float(w[library.family == label].sum() / w.sum()) if w.sum() else np.nan
        for label in np.unique(library.family)
    }


def fit_weights(
    *constraints: OrbitConstraint,
    library: OrbitLibrary | None = None,
    total_mass: Any = None,
    groups: Any = None,
    regularization: float = 0.0,
    penalty: Any = None,
    prior: Any = None,
    solver: str | Callable[[WeightProblem], Any] = "auto",
    solver_id: str | None = None,
    tolerance: float = 1.0e-9,
    max_iter: int = 4000,
) -> WeightFit:
    """Fit a nonnegative discrete distribution in a fixed field.

    Parameters
    ----------
    *constraints : OrbitConstraint
        Distinct named blocks on the same orbit columns.
    library : OrbitLibrary, optional
        Bring the launch metadata, family evidence and valid columns into
        the result. Automatically supplied by library.fit.
    total_mass : scalar, optional
        Exact total in Msol. Use a block's total method for light or a
        soft normalization. All include off-detector mass.
    groups : array-like or "parent", optional
        Tie the masses within each integer-labelled group. A bundle is
        eligible only if every member is valid.
    regularization : float, default 0
        Coefficient of the squared penalty in the objective.
    penalty, prior : optional
        Matrix P (identity by default) and reference masses p (zero by
        default) for ||P(w-p)||². P operates on original orbit columns.
    solver : str or callable, default "auto"
        Use nnls, projected, slsqp, or a function of one WeightProblem
        returning one nonnegative mass per independent bundle.
    solver_id : str, optional
        Stable versioned identity required for a custom solver.
    tolerance, max_iter : float and int, optional
        Stopping settings for iterative solvers.

    Returns
    -------
    WeightFit
        Original columns, predictions, costs and identifiability evidence.

    Notes
    -----
    Hard infeasibility raises InfeasibleConstraints. A failed numerical
    iteration raises RuntimeError. Large soft residuals are reported in
    their own units. Regularization does not add observational information.

    Examples
    --------
    >>> from pynbodyext.analysis.schwarzschild import OrbitConstraint, fit_weights
    >>> fit_weights(OrbitConstraint([[1, 0], [0, 1]], [2, 5])).weights.round(5).tolist()
    [2.0, 5.0]
    """
    strength = scalar_in_units(regularization, None, "regularization")
    tol = scalar_in_units(tolerance, None, "tolerance")
    iterations = as_integer(max_iter, "max_iter")
    if strength < 0 or not 0 < tol < 1:
        raise ValueError("Require nonnegative regularization and tolerance between zero and one.")
    if callable(solver) and (not isinstance(solver_id, str) or not solver_id.strip()):
        raise ValueError("Supply solver_id for a custom solver.")
    if not callable(solver) and solver_id is not None:
        raise ValueError("solver_id applies only to a custom solver.")
    system = _assemble(constraints, library, total_mass, groups)
    reg, ref, reg_id = _penalty(system, strength, penalty, prior)
    a = stack([system.data, reg], system.expansion.shape[1]) if strength else system.data
    problem = WeightProblem(a, np.r_[system.target, ref], system.equality, system.rhs, tol, iterations)
    x, method, steps, check = solve(problem, solver)
    # Release the augmented design before reconstructing diagnostic maps.
    del problem, a
    weights = system.expansion @ x
    residuals, chi2 = _residuals(system, weights)
    cost = float(np.linalg.norm(reg @ x - ref) ** 2)
    if not np.isfinite(chi2 + cost):
        raise RuntimeError("Nonfinite fit objective.")
    key = signature(
        system.identity,
        tuple(block["signature"] for block in residuals.values()),
        matrix_identity(system.expansion),
        strength,
        reg_id,
        method,
        solver_id,
        tol,
        iterations,
    )
    count = float((weights.sum() / np.linalg.norm(weights)) ** 2) if np.any(weights) else 0.0
    fit = WeightFit(
        weights=SimArray(weights, "Msol"),
        bundle_masses=SimArray(x, "Msol"),
        bundle_index=_indices(system.expansion),
        residuals=residuals,
        chi2=chi2,
        penalty=cost,
        objective=chi2 + cost,
        regularization=strength,
        regularization_signature=reg_id,
        solver=method,
        solver_id=solver_id,
        iterations=steps,
        solver_check=check,
        tolerance=tol,
        max_iter=iterations,
        effective_orbits=count,
        diagnostics=identifiability(system.data, system.equality),
        library_signature=system.identity,
        signature=key,
    )
    if library is not None:
        _evidence(fit, library)
    return fit


def _indices(expansion: Any) -> np.ndarray:
    labels = np.full(expansion.shape[0], -1, dtype=int)
    rows, columns = expansion.nonzero()
    labels[rows] = columns
    return labels


def fraction_bounds(
    selection: Any,
    *constraints: OrbitConstraint,
    total_mass: Any,
    tolerance: float = 0.0,
    library: OrbitLibrary | None = None,
    groups: Any = None,
) -> OrbitComparison:
    """Bound the mass fraction in a subset using two linear programs.

    Parameters
    ----------
    selection : boolean array or str
        One flag per orbit, or a family candidate from the supplied library.
    *constraints : OrbitConstraint
        Materialized soft and hard blocks. No regularization enters the bounds.
    total_mass : scalar
        Positive fixed mass in Msol including all uncovered regions.
    tolerance : float, default 0
        Maximum absolute residual per Cholesky-whitened soft component.
        This specifies a box in a particular row order. The joint chi-square can vary.
    library, groups : optional
        Original library and tying constraints as for fit_weights.

    Returns
    -------
    OrbitComparison
        Minimum and maximum feasible fractions and their witness masses.

    Notes
    -----
    The interval is conditional on the sampled columns and observational
    tolerance. It has no automatic frequentist or Bayesian coverage.

    Examples
    --------
    >>> from pynbodyext.analysis.schwarzschild import OrbitConstraint, fraction_bounds
    >>> data = OrbitConstraint([[1, 0, 0]], [1.0])
    >>> region = fraction_bounds([False, True, False], data, total_mass=4.0)
    >>> region.lower, region.upper
    (0.0, 0.75)
    """
    total = scalar_in_units(total_mass, "Msol", "total_mass")
    slack = scalar_in_units(tolerance, None, "tolerance")
    if total <= 0 or slack < 0:
        raise ValueError("Require positive total mass and nonnegative tolerance.")
    problem = _assemble(constraints, library, total, groups)
    if isinstance(selection, str):
        if library is None or selection not in library.family:
            raise ValueError("The supplied library must contain the requested family.")
        selection = library.family == selection
    subset = np.asarray(selection)
    if subset.shape != (problem.expansion.shape[0],) or subset.dtype.kind != "b" or np.ma.is_masked(selection):
        raise ValueError("Use a boolean selection in original orbit order.")
    cost = problem.expansion.T @ subset.astype(float)
    if not len(cost) or not sparse.issparse(problem.data):
        raise ValueError("Require eligible columns and materialized constraints.")
    e, d = problem.equality, problem.rhs / total
    a, b = problem.data, problem.target / total
    upper, limit = None, None
    if not slack:
        e, d = stack([e, a], len(cost)), np.r_[d, b]
    elif len(b):
        upper = sparse.vstack((a, -a), format="csr")
        limit = np.r_[b, -b] + slack / total
    lo, hi = (linear_program(sign * cost, e, d, upper, limit) for sign in (1, -1))
    return OrbitComparison(
        lower=float(cost @ lo),
        upper=float(cost @ hi),
        tolerance=slack,
        lower_weights=SimArray(problem.expansion @ lo * total, "Msol"),
        upper_weights=SimArray(problem.expansion @ hi * total, "Msol"),
        selection=subset.copy(),
        library_signature=problem.identity,
        signature=signature(
            problem.identity,
            tuple(c.signature for c in problem.constraints),
            matrix_identity(problem.expansion),
            subset,
            slack,
        ),
    )
