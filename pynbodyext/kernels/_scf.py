"""Project particles onto real spherical cusp or core bases and differentiate the expansion."""

from collections.abc import Iterator
from math import exp, lgamma, log, pi, sqrt

import numpy as np
from scipy.special import eval_gegenbauer

from pynbodyext.kernels._orbit_units import Field, operation
from pynbodyext.util._integers import as_integer


def orders(nmax: int, lmax: int, symmetry: str, basis: str) -> tuple[int, int]:
    """Bound both the memory per particle and the range of the unscaled polynomials."""
    n, l = as_integer(nmax, "nmax", 0), as_integer(lmax, "lmax", 0)
    if n > 64 or l > 16:
        raise ValueError("Supported orders are 0 <= nmax <= 64 and 0 <= lmax <= 16.")
    if not isinstance(symmetry, str) or symmetry not in ("none", "axisymmetric", "triaxial"):
        raise ValueError("symmetry must be none, axisymmetric or triaxial.")
    if not isinstance(basis, str) or basis not in ("hernquist", "plummer"):
        raise ValueError("basis must be hernquist or plummer.")
    return n, l


def _alpha(l: int, core: bool) -> float:
    return l + 1.0 if core else 2 * l + 1.5


def _inverse_norm(n: int, l: int, core: bool) -> float:
    """Reciprocal absolute density-potential inner product for angular mean square one."""
    alpha = _alpha(l, core)
    k: float
    if core:
        k = 4 * (n + l + 1) ** 2 - 1
        power = 4 * l + 4
    else:
        k = 0.5 * n * (n + 4 * l + 3) + (l + 1) * (2 * l + 1)
        power = 8 * l + 4
    return exp(
        power * log(2) - log(pi * k) + lgamma(n + 1) + log(n + alpha) + 2 * lgamma(alpha) - lgamma(n + 2 * alpha)
    )


def _angular_norm(l: int) -> np.ndarray:
    """Real harmonics in order m=0, cos(1), sin(1), ..., cos(l), sin(l)."""
    norm = np.full(2 * l + 1, sqrt(2 * l + 1))
    for m in range(1, l + 1):
        norm[2 * m - 1 : 2 * m + 1] *= sqrt(2 * exp(lgamma(l - m + 1) - lgamma(l + m + 1)))
    return norm


def _coordinates(points: np.ndarray, scale: float, core: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    relative = points / scale
    radius = np.linalg.norm(relative, axis=1)
    if core:
        t = 1 / np.hypot(1.0, radius)
        return t, relative.T * t**2, relative * t[:, None]
    t = 1 / (1 + radius)
    direction = np.divide(relative, radius[:, None], out=np.zeros_like(relative), where=radius[:, None] > 0)
    return t, relative.T * t**2, direction


def _solid(u: np.ndarray, lmax: int) -> Iterator[np.ndarray]:
    """Regular solid harmonics r^l P_l^m(z/r) exp(i m phi), including on the polar axis."""
    x, y, z = u
    xy = x + 1j * y
    r2 = np.sum(u * u, axis=0)
    prev = np.ones((1, len(z)), dtype=complex)
    yield prev
    older = prev
    for l in range(1, lmax + 1):
        q = np.empty((l + 1, len(z)), dtype=complex)
        q[l] = -(2 * l - 1) * xy * prev[l - 1]
        q[l - 1] = (2 * l - 1) * z * prev[l - 1]
        if l > 1:
            m = np.arange(l - 1)[:, None]
            q[:-2] = ((2 * l - 1) * z * prev[:-1] - (l + m - 1) * r2 * older) / (l - m)
        yield q
        older, prev = prev, q


def zonal_average(coefficients: np.ndarray, axis: np.ndarray) -> np.ndarray:
    """Retain even zonal terms in a frame with the supplied unit pole.

    The azimuthal projection of each degree at its new north pole equals
    its original value there. Only the zonal harmonic survives at a pole.
    """
    result = np.zeros_like(coefficients)
    lmax = int(np.sqrt(coefficients.shape[1])) - 1
    for l, q in enumerate(_solid(axis[:, None], lmax)):
        if l % 2:
            continue
        value = np.empty(2 * l + 1)
        value[0] = q[0, 0].real
        value[1::2], value[2::2] = q[1:, 0].real, q[1:, 0].imag
        basis = value * (_angular_norm(l) / sqrt(2 * l + 1))
        result[:, l * l] = coefficients[:, l * l : (l + 1) ** 2] @ basis
    return result


def project(
    points: np.ndarray, mass: np.ndarray, scale: float, nmax: int, lmax: int, symmetry: str, basis: str
) -> np.ndarray:
    """Sum the discrete biorthogonal projection in bounded blocks."""
    n = np.arange(nmax + 1)[:, None]
    core = basis == "plummer"
    coefficients = np.zeros((nmax + 1, (lmax + 1) ** 2))
    for start in range(0, len(points), 8192):
        block = slice(start, start + 8192)
        t, u, _ = _coordinates(points[block], scale, core)
        xi = 1 - 2 * t**2 if core else 1 - 2 * t
        for l, q in enumerate(_solid(u, lmax)):
            if symmetry == "triaxial" and l % 2:
                continue
            radial = eval_gegenbauer(n, _alpha(l, core), xi) * (mass[block] * t)
            out = coefficients[:, l * l : (l + 1) ** 2]
            out[:, 0] += np.einsum("ij,j->i", radial, q[0].real)
            if symmetry == "none":
                values = radial @ q[1:].T
                out[:, 1::2] += values.real
                out[:, 2::2] += values.imag
            elif symmetry == "triaxial":
                out[:, 3::4] += radial @ q[2::2].real.T
    for l in range(lmax + 1):
        inv_norm = np.array([_inverse_norm(i, l, core) for i in range(nmax + 1)])
        coefficients[:, l * l : (l + 1) ** 2] *= inv_norm[:, None] * _angular_norm(l)
    if not np.isfinite(coefficients).all():
        raise ValueError("Non-finite expansion coefficients. Check the scale and source masses.")
    return coefficients


def _weights(coefficients: np.ndarray, l: int) -> tuple[np.ndarray, np.ndarray]:
    """Contract the Cartesian derivative identities with fixed expansion weights once.

    For Q_lm, d_z lowers l with factor (l+m). The operators d_x +/- i d_y
    lower l and shift m by +/- 1, with factors 1 and -(l+m)(l+m-1).
    The zonal term needs the conjugate negative order, handled separately.
    """
    c = coefficients[:, l * l : (l + 1) ** 2] * _angular_norm(l)
    a = np.column_stack((c[:, 0], c[:, 1::2] - 1j * c[:, 2::2]))
    grad = np.zeros((3, len(c), l), dtype=complex)
    if l:
        grad[2] = a[:, :-1] * (l + np.arange(l))
        if l > 1:
            grad[0, :, 1] = c[:, 0]
            grad[1, :, 1] = -1j * c[:, 0]
        for m in range(1, l + 1):
            lower = -0.5 * (l + m) * (l + m - 1) * a[:, m]
            grad[0, :, m - 1] += lower
            grad[1, :, m - 1] += 1j * lower
            if m + 1 < l:
                grad[0, :, m + 1] += 0.5 * a[:, m]
                grad[1, :, m + 1] -= 0.5j * a[:, m]
    return a, grad


def scf_field(coefficients: np.ndarray, scale: float, gravity: float, backend: str, basis: str) -> Field:
    """Compile angular weights, then evaluate Phi and -grad Phi together in physical units."""
    lmax = int(np.sqrt(coefficients.shape[1])) - 1
    core = basis == "plummer"
    kernel = operation("scf_plummer_evaluate" if core else "scf_evaluate", backend)
    if kernel is not None:
        norms = np.concatenate([_angular_norm(l) for l in range(lmax + 1)])
        native_weights = np.ascontiguousarray((coefficients * norms).T)
        return lambda points: kernel(points, native_weights, scale, gravity)
    n = np.arange(len(coefficients))[:, None]
    weights = [_weights(coefficients, l) for l in range(lmax + 1)]

    def evaluate(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        t, u, direction = _coordinates(points, scale, core)
        xi = 1 - 2 * t**2 if core else 1 - 2 * t
        derivative = 4 * t**2 if core else 2 * t
        phi = np.zeros(len(t))
        radial = np.zeros(len(t))
        gradient = np.zeros((3, len(t)))
        previous = np.empty((0, len(t)))
        for l, q in enumerate(_solid(u, lmax)):
            a, grad = weights[l]
            alpha = _alpha(l, core)
            c = eval_gegenbauer(n, alpha, xi)
            amp = (a @ q).real
            value = np.einsum("ij,ij->j", amp, c)
            phi += value
            # The solid harmonic already contains t^(2l). Homogeneity gives
            # its radial correction without dividing by r or sin(theta).
            radial -= (2 * l + 1) * value
            if len(n) > 1:
                dc = 2 * alpha * eval_gegenbauer(n[:-1], alpha + 1, xi)
                radial += derivative * np.einsum("ij,ij->j", amp[1:], dc)
            if l:
                gradient += np.einsum("kij,ij->kj", (grad @ previous).real, c)
            previous = q
        acc = (gradient * t + direction.T * radial) * (gravity / scale**2 * t**2)
        return -gravity / scale * t * phi, acc.T

    return evaluate
