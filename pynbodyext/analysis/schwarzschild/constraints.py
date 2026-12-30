"""Measured and user-supplied linear constraints with explicit units and error models."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, Any

import numpy as np
from pynbody import units
from scipy import sparse
from scipy.linalg import cholesky
from scipy.sparse.linalg import LinearOperator

from pynbodyext.calculate.store.measurements import Measurement
from pynbodyext.kernels.orbit_signals import pack, unpack
from pynbodyext.kernels.orbit_units import SPEED, physical

from .storage import OrbitStorage, signature

if TYPE_CHECKING:
    from pathlib import Path


class _EquationRows(OrbitStorage, Measurement):
    """One portable materialized equation block with its numerical row metadata."""


def _array(values: Any, name: str) -> np.ndarray:
    a = np.asarray(values)
    if np.ma.is_masked(values) or a.dtype.kind not in "iuf" or not np.isfinite(a).all():
        raise ValueError(f"{name} must be real and finite.")
    return a.astype(float, copy=True)


def _in_units(values: Any, name: str, unit: Any) -> np.ndarray:
    if units.has_unit(values):
        if unit is None:
            raise ValueError("Supply numerical rows in each field's own units for a mixed constraint.")
        values = physical(values, unit, name)
    return _array(values, name)


def _covariance(covariance: Any, n: int) -> np.ndarray:
    cov = _array(covariance, "covariance")
    if cov.shape != (n, n) or not np.allclose(cov, cov.T, rtol=1e-10, atol=0):
        raise ValueError("Supply a symmetric covariance in constraint row order.")
    try:
        cholesky(cov, lower=True)
    except np.linalg.LinAlgError as exc:
        raise ValueError("Covariance must be positive definite. Put exact equations in hard constraints.") from exc
    return cov


def matrix_identity(matrix: Any) -> tuple[Any, ...]:
    """Fingerprint a canonical numerical matrix without densifying it."""
    if sparse.issparse(matrix):
        a = matrix.tocsr()
        # Do not expand large sparse arrays into base64 and JSON just to
        # hash them. Include the type and length of each numeric buffer.
        buffers = tuple(
            (v.dtype.str, v.size, hashlib.sha256(np.ascontiguousarray(v).data).hexdigest())
            for v in (a.indptr, a.indices, a.data)
        )
        return a.shape, buffers
    return (matrix,)


@dataclass(frozen=True, eq=False)
class OrbitConstraint:
    """A block of equations on ordered orbit masses.

    Parameters
    ----------
    matrix, target : array-like
        A finite (rows, orbits) matrix or sparse equivalent, and target
        values in row order. State coefficients per solar mass.
    error, covariance : optional
        Positive standard deviations or a positive definite covariance in
        the same numerical units. Omission gives unit errors for soft data.
    hard : bool, default False
        Enforce equality. No error model can accompany an exact constraint.
    name : str, optional
        Unique label for reporting predictions and residuals.
    library_signature, source_signature, valid : optional
        Column identity, measurement identity and eligible orbits, supplied
        automatically by a contribution block. Custom matrix operators must
        provide a stable source_signature.
    unit, map_shape, index : optional
        Metadata for reconstructing selected rows and masked residual maps.

    Notes
    -----
    A caller-supplied matrix is responsible for its column order and row
    units. Keep any user-provided operator immutable during optimization.

    Examples
    --------
    >>> from pynbodyext.analysis.schwarzschild import OrbitConstraint
    >>> exact = OrbitConstraint([[1, 1]], [7], hard=True, name="total")
    >>> exact.matrix.shape
    (1, 2)
    """

    matrix: Any
    target: Any
    error: Any = None
    covariance: Any = None
    hard: bool = False
    name: str = "data"
    library_signature: str | None = None
    source_signature: str | None = None
    valid: np.ndarray | None = None
    unit: str = "1"
    map_shape: tuple[int, ...] | None = None
    index: np.ndarray | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip() or not isinstance(self.hard, bool):
            raise ValueError("A constraint needs a nonempty name and boolean hard flag.")
        if not isinstance(self.unit, str) or not self.unit.strip():
            raise ValueError("Specify one row unit or 'mixed' for numerical blocks.")
        unit = None if self.unit == "mixed" else units.Unit(self.unit)
        a = self.matrix
        if isinstance(a, LinearOperator):
            if not self.source_signature:
                raise ValueError("Custom operators require source_signature.")
        else:
            if sparse.issparse(a):
                if a.dtype.kind not in "iuf":
                    raise ValueError("Constraint coefficients must be real.")
                a = sparse.csr_matrix(a, dtype=float, copy=True)
            else:
                per_mass = None if unit is None else unit / units.Unit("Msol")
                a = sparse.csr_matrix(_in_units(a, "coefficient matrix", per_mass))
            a.sum_duplicates()
            a.eliminate_zeros()
            if not np.isfinite(a.data).all():
                raise ValueError("Nonfinite constraint matrix.")
        b = _in_units(self.target, "target", unit).ravel()
        if a.shape[0] != len(b) or not len(b) or not a.shape[1]:
            raise ValueError("Require nonempty constraints with a target per matrix row.")
        if self.valid is not None:
            valid = np.asarray(self.valid)
            if np.ma.is_masked(self.valid) or valid.shape != (a.shape[1],) or valid.dtype.kind != "b":
                raise ValueError("Invalid orbit eligibility mask.")
            object.__setattr__(self, "valid", valid.copy())
        if self.map_shape is not None or self.index is not None:
            index = np.asarray(self.index)
            if (
                not self.map_shape
                or any(type(n) is not int or n < 1 for n in self.map_shape)
                or index.shape != b.shape
                or index.dtype.kind not in "iu"
                or np.ma.is_masked(self.index)
                or np.any(index < 0)
                or np.any(index >= np.prod(self.map_shape))
                or len(np.unique(index)) != len(b)
            ):
                raise ValueError("Supply a map shape and unique included indices in row order.")
            object.__setattr__(self, "index", index.copy())
        if (self.hard and (self.error is not None or self.covariance is not None)) or (
            self.error is not None and self.covariance is not None
        ):
            raise ValueError("Choose hard equality, error or covariance.")
        object.__setattr__(self, "matrix", a)
        object.__setattr__(self, "target", b)
        if self.error is not None:
            err = _in_units(self.error, "error", unit)
            if err.shape not in ((), (len(b),)) or np.any(err <= 0):
                raise ValueError("Specify positive error per target or one common deviation.")
            object.__setattr__(self, "error", np.broadcast_to(err, b.shape).copy())
        if self.covariance is not None:
            cov = self.covariance
            if units.has_unit(cov):
                cov = _in_units(cov, "covariance", None if unit is None else unit**2)
            object.__setattr__(self, "covariance", _covariance(cov, len(b)))

    def save(self, path: str | Path) -> None:
        """Save materialized equations in a new archive, including masks and uncertainties.

        Reconstruct a streaming operator from its contribution file or
        user code. Arbitrary callbacks are never serialized.
        """
        if isinstance(self.matrix, LinearOperator):
            raise ValueError("Save the source of a streaming operator or materialize its columns.")
        n = self.matrix.shape[1]
        meta = {f.name: getattr(self, f.name) for f in fields(self) if f.name != "matrix"}
        record = _EquationRows(meta=meta, n_columns=n, blocks=((n, pack({"matrix": self.matrix.tocsc()})),))
        record.save(path)

    @classmethod
    def load(cls, path: str | Path) -> OrbitConstraint:
        """Revalidate saved numerical rows and restore the original column identity."""
        record = _EquationRows.load(path)
        meta = record["meta"]
        a = unpack(record["blocks"][0][1], "matrix", (len(meta["target"]), record["n_columns"]))
        return cls(a, **meta)

    @property
    def signature(self) -> str:
        """Identify equations independently of the optimizer."""
        matrix = None if isinstance(self.matrix, LinearOperator) else matrix_identity(self.matrix)
        return signature(
            self.source_signature,
            self.library_signature,
            matrix,
            self.valid,
            self.target,
            self.error,
            self.covariance,
            self.hard,
            self.name,
            self.unit,
            self.map_shape,
            self.index,
        )


def raw_moments(
    flux: Any, velocity: Any, dispersion: Any, covariance: Any, *, convention: str, flux_unit: str = "1"
) -> tuple[np.ndarray, np.ndarray]:
    """Linearize the measurement errors of true LOS moments into extensive coordinates.

    Parameters
    ----------
    flux, velocity, dispersion : array-like
        Positive flux, signed first moment and positive central rms about
        that mean. Speeds are in km/s. All arrays share the pixel shape.
    covariance : array-like
        Full positive definite covariance in numerical flux and km/s units,
        in field-major order (all F, then all V, then all sigma). Includes
        cross-pixel correlations.
    convention : str
        Explicitly pass "moments". Parameters of a Gaussian or truncated
        Gauss-Hermite fit need a separate observation model.
    flux_unit : str, default "1"
        Physical or relative linear flux unit for the first field.

    Returns
    -------
    target, covariance : ndarray
        Stacked F, FV, F(V²+sigma²) and first-order J C J^T.

    Notes
    -----
    This local conversion can bias the likelihood for large errors.
    Avoid a flux/LOSVD double count. At zero dispersion the Jacobian
    is singular. Use direct raw constraints there.

    Examples
    --------
    >>> import numpy as np
    >>> from pynbodyext.analysis.schwarzschild import raw_moments
    >>> raw_moments([2], [3], [4], np.eye(3), convention="moments")[0].tolist()
    [2.0, 6.0, 50.0]
    """
    if convention != "moments":
        raise ValueError("Only true moments convert directly. Gaussian-fit parameters are not raw moments.")
    f = physical(flux, flux_unit, "flux")
    v = physical(velocity, SPEED, "velocity")
    s = physical(dispersion, SPEED, "dispersion")
    if f.shape != v.shape or f.shape != s.shape or not f.size or np.any(f <= 0) or np.any(s <= 0):
        raise ValueError("Use matching moments with positive flux and dispersion.")
    f, v, s = f.ravel(), v.ravel(), s.ravel()
    n = len(f)
    if units.has_unit(covariance):
        raise ValueError("Supply numerical covariance in the mixed flux and velocity basis.")
    cov = _covariance(covariance, 3 * n)
    m2 = v * v + s * s
    jac = sparse.bmat(
        [
            [sparse.eye(n), None, None],
            [sparse.diags(v), sparse.diags(f), None],
            [sparse.diags(m2), sparse.diags(2 * f * v), sparse.diags(2 * f * s)],
        ],
        format="csr",
    )
    transformed = jac @ cov @ jac.T
    return np.concatenate((f, f * v, f * m2)), (transformed + transformed.T) / 2
