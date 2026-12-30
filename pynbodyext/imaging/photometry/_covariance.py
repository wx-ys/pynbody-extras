"""Known Gaussian noise on selected detector pixels, in squared image units."""

from __future__ import annotations

from hashlib import sha256
from typing import TYPE_CHECKING, Any

import numpy as np
from pynbody import units
from scipy.fft import irfft2, rfft2
from scipy.linalg import cho_solve, cholesky, solve_triangular

from pynbodyext.imaging.registration import factor
from pynbodyext.util.arrays import unit_label_for_storage

if TYPE_CHECKING:
    from pynbodyext.imaging.image import ImageData

# Cap the order of a dense factor, including the missing-pixel correction.
_MAX_ORDER = 2048


def _array(value: Any, image: ImageData, shape: tuple[int, int], name: str) -> np.ndarray:
    raw = np.asarray(value)
    if raw.shape != shape or raw.dtype.kind not in "iuf" or np.ma.is_masked(value):
        raise ValueError(f"{name} must be a real array of shape {shape}.")
    label = unit_label_for_storage(getattr(value, "units", None))
    if label is None:
        return np.asarray(raw, dtype=float)
    if unit_label_for_storage(image.units) is None:
        raise ValueError(f"Labelled {name} requires image units.")
    context: dict[str, float] = getattr(value, "conversion_context", dict)()
    return raw * factor(label, units.Unit(image.units) ** 2, context, image.conversion_context)


def _chol(matrix: np.ndarray) -> np.ndarray:
    try:
        return cholesky(matrix, lower=True, check_finite=False)
    except np.linalg.LinAlgError as exc:
        raise ValueError("The selected Gaussian covariance must be positive definite.") from exc


def _logdet(lower: np.ndarray) -> float:
    return 2 * float(np.log(np.diag(lower)).sum())


def _digest(values: np.ndarray) -> str:
    return sha256(np.asarray(values, dtype="<f8").tobytes()).hexdigest()


def _error(actual: np.ndarray, expected: np.ndarray) -> float:
    error = float(np.linalg.norm(actual - expected) / np.linalg.norm(expected))
    if not np.isfinite(error):
        raise ValueError("Nonfinite covariance solve. Check the scale and conditioning.")
    return error


def _probe(size: int) -> np.ndarray:
    # No interaction with the simulation or optimizer random streams.
    return np.random.default_rng(0).standard_normal(size)


class Dense:
    """Cholesky factor of a valid-pixel marginal in row-major detector order."""

    def __init__(self, matrix: np.ndarray, valid: np.ndarray, method: str = "cholesky") -> None:
        self.valid = valid
        if not np.all(np.isfinite(matrix)) or np.any(np.diag(matrix) <= 0):
            raise ValueError("The selected covariance must be finite with a positive diagonal.")
        sigma = np.sqrt(np.diag(matrix))
        if np.any(np.abs(matrix - matrix.T) > 1e-12 * np.outer(sigma, sigma)):
            raise ValueError("The selected covariance must be symmetric.")
        matrix = matrix + (matrix.T - matrix) * 0.5
        self.lower = _chol(matrix)
        self.rows = len(matrix)
        self.logdet = _logdet(self.lower)
        probe = _probe(self.rows)
        recovered = matrix @ cho_solve((self.lower, True), probe, check_finite=False)
        self.info = {
            "method": method,
            "logdet": self.logdet,
            "probe_error": _error(recovered, probe),
            "digest": _digest(matrix),
        }

    def whiten(self, values: np.ndarray) -> np.ndarray:
        return solve_triangular(self.lower, values, lower=True, check_finite=False)

    def sample(self, rng: np.random.Generator) -> np.ndarray:
        return self.lower @ rng.standard_normal(self.rows)


def _submatrix(lags: np.ndarray, selection: np.ndarray) -> np.ndarray:
    """Covariance or precision submatrix of a 2-D circulant operator."""
    y, x = np.nonzero(selection)
    return lags[y[:, None] - y, x[:, None] - x]


class Periodic:
    """Exact periodic stationary whitening with optional missing-pixel elimination."""

    def __init__(self, power: np.ndarray, valid: np.ndarray) -> None:
        self.valid = valid
        self.rows = valid.size
        self.missing = np.nonzero(~valid)
        self.spectrum = power[:, : valid.shape[1] // 2 + 1].copy()
        self.root = np.sqrt(self.spectrum)
        self.lower = None
        self.logdet = float(np.log(power).sum())
        if len(self.missing[0]):
            # Q = C^-1. Jacobi's identity gives det(C_vv) = det(C) det(Q_mm).
            lags = irfft2(1 / self.spectrum, s=valid.shape)
            self.lower = _chol(_submatrix(lags, ~valid))
            self.logdet += _logdet(self.lower)
        condition = float(power.max() / power.min())
        # Reproject when the full precision can lose half the working digits.
        self.refined = bool(self.lower is not None and condition > np.finfo(float).eps ** -0.5)
        probe = _probe(int(valid.sum()))
        if self.refined:
            precision = self._filter(self.whiten(probe).reshape(valid.shape), 1 / self.root)
        else:
            precision = self._filter(self._complete(probe), 1 / self.spectrum)
        precision[self.missing] = 0
        recovered = self._filter(precision, self.spectrum)[valid]
        self.info = {
            "method": "periodic_fft",
            "logdet": self.logdet,
            "probe_error": _error(recovered, probe),
            "digest": _digest(power),
            "missing": len(self.missing[0]),
            "spectral_condition": condition,
            "refined": self.refined,
        }

    def _filter(self, field: np.ndarray, multiplier: np.ndarray) -> np.ndarray:
        frequency = rfft2(field, axes=(0, 1))
        frequency *= multiplier if field.ndim == 2 else multiplier[:, :, None]
        return irfft2(frequency, s=self.valid.shape, axes=(0, 1))

    def _complete(self, values: np.ndarray) -> np.ndarray:
        shape = self.valid.shape + values.shape[1:]
        if self.lower is None:
            return values.reshape(shape)
        field = np.zeros(shape)
        field[self.valid] = values
        # Minimize the full quadratic over unobserved entries. Zero filling
        # alone would condition on those pixels instead of marginalizing them.
        rhs = self._filter(field, 1 / self.spectrum)[self.missing]
        field[self.missing] = -cho_solve((self.lower, True), rhs, check_finite=False)
        return field

    def whiten(self, values: np.ndarray) -> np.ndarray:
        # A rectangular square root with n_valid independent directions.
        white = self._filter(self._complete(values), 1 / self.root)
        if self.refined:
            # Remove roundoff in the span of the missing columns B of C^-1/2.
            # B.T @ B is Q_mm, already factored. No dense pixel design is needed.
            residual = self._filter(white, 1 / self.root)[self.missing]
            correction = np.zeros_like(white)
            correction[self.missing] = cho_solve((self.lower, True), residual, check_finite=False)
            white -= self._filter(correction, 1 / self.root)
        return white.reshape((self.rows,) + values.shape[1:])

    def sample(self, rng: np.random.Generator) -> np.ndarray:
        return self._filter(rng.standard_normal(self.valid.shape), self.root)[self.valid]


def whitening(image: ImageData, valid: np.ndarray, covariance: Any, noise_power: Any) -> Dense | Periodic:
    """Factor a fixed covariance without materializing a full stationary matrix."""
    if isinstance(covariance, (Dense, Periodic)):
        if not np.array_equal(valid, covariance.valid):
            raise ValueError("Precomputed covariance and fit mask differ.")
        return covariance
    n = int(valid.sum())
    if not n:
        raise ValueError("Each band requires at least one valid pixel.")
    if covariance is not None:
        if n > _MAX_ORDER:
            raise ValueError(f"Dense covariance supports up to {_MAX_ORDER} valid pixels. Consider noise_power.")
        matrix = _array(covariance, image, (valid.size, valid.size), "covariance")
        selected = np.flatnonzero(valid)
        return Dense(matrix[np.ix_(selected, selected)], valid)
    power = _array(noise_power, image, valid.shape, "noise_power")
    opposite = np.roll(power[::-1, ::-1], (1, 1), axis=(0, 1))
    if not (np.all(np.isfinite(power)) and np.all(power > 0) and np.allclose(power, opposite, rtol=1e-12, atol=0)):
        raise ValueError("noise_power requires finite, strictly positive, even FFT eigenvalues.")
    power = power + (opposite - power) * 0.5
    if valid.size - n <= min(_MAX_ORDER, n):
        return Periodic(power, valid)
    if n <= _MAX_ORDER:
        lags = irfft2(power[:, : valid.shape[1] // 2 + 1], s=valid.shape)
        return Dense(_submatrix(lags, valid), valid, "periodic_cholesky")
    raise ValueError(f"Periodic whitening requires at most {_MAX_ORDER} missing or valid pixels for the dense block.")
