"""Project particles onto real spherical cusp or core bases and differentiate the expansion."""

from collections.abc import Iterator
from math import exp, lgamma, log, pi, sqrt

import numpy as np
from scipy.special import eval_gegenbauer

from pynbodyext.kernels._mode_statistics import mode_filter
from pynbodyext.kernels._orbit_units import ResolvedField, operation
from pynbodyext.util._integers import as_integer

MAX_ORDER = 64
MAX_DEGREE = 16


def orders(nmax: int, lmax: int, symmetry: str, basis: str) -> tuple[int, int]:
    """Bound both the memory per particle and the range of the unscaled polynomials."""
    n, l = as_integer(nmax, "nmax", 0), as_integer(lmax, "lmax", 0)
    if n > MAX_ORDER or l > MAX_DEGREE:
        raise ValueError(f"Supported orders are 0 <= nmax <= {MAX_ORDER} and 0 <= lmax <= {MAX_DEGREE}.")
    if not isinstance(symmetry, str) or symmetry not in ("none", "axisymmetric", "axisymmetric_even", "triaxial"):
        raise ValueError("symmetry must be none, axisymmetric, axisymmetric_even or triaxial.")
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


def _solid(u: np.ndarray, lmax: int, *, zonal: bool = False) -> Iterator[np.ndarray]:
    """Regular solid harmonics r^l P_l^m(z/r) exp(i m phi), including on the polar axis."""
    x, y, z = u
    xy = x + 1j * y
    r2 = np.sum(u * u, axis=0)
    prev = np.ones((1, len(z)), dtype=complex)
    yield prev
    older = prev
    for l in range(1, lmax + 1):
        q = np.empty((1 if zonal else l + 1, len(z)), dtype=complex)
        if not zonal:
            q[l] = -(2 * l - 1) * xy * prev[l - 1]
        if not zonal or l == 1:
            q[l - 1] = (2 * l - 1) * z * prev[l - 1]
        if l > 1:
            count = 1 if zonal else l - 1
            m = np.arange(count)[:, None]
            q[:count] = ((2 * l - 1) * z * prev[:count] - (l + m - 1) * r2 * older) / (l - m)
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


def _real_modes(symmetry: str, l: int, m: int) -> int:
    """Number of real coefficients retained from a harmonic, cosine first."""
    if symmetry in ("axisymmetric_even", "triaxial") and l % 2:
        return 0
    if m == 0:
        return 1
    if symmetry == "none":
        return 2
    return int(symmetry == "triaxial" and m % 2 == 0)


def harmonic_count(symmetry: str, lmax: int) -> int:
    """Count allowed real harmonics before noise filtering."""
    return sum(_real_modes(symmetry, l, m) for l in range(lmax + 1) for m in range(l + 1))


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
        zonal = symmetry in ("axisymmetric", "axisymmetric_even")
        for l, q in enumerate(_solid(u, lmax, zonal=zonal)):
            if not _real_modes(symmetry, l, 0):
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


def radial_sequence(x: np.ndarray, alpha: float, nmax: int) -> np.ndarray:
    """Evaluate all Gegenbauer orders together in linear time."""
    c = np.empty((nmax + 1, len(x)))
    c[0] = 1
    if nmax:
        c[1] = 2 * alpha * x
    for n in range(2, nmax + 1):
        c[n] = (2 * (n + alpha - 1) * x * c[n - 1] - (n + 2 * alpha - 2) * c[n - 2]) / n
    return c


def _sampling_covariance(
    raw: np.ndarray,
    variance: np.ndarray,
    cross: np.ndarray,
    first: np.ndarray,
    fractions: np.ndarray,
    draws: np.ndarray,
    weights: np.ndarray,
    lmax: int,
) -> dict[str, np.ndarray]:
    """Centre the bootstrap draws or finish the fixed-total influence moments."""
    count = 0
    if np.count_nonzero(fractions) < 2:
        variance.fill(0)
        cross.fill(0)
    elif len(draws):
        good = weights > 0
        count = int(np.count_nonzero(good))
        if count < 2:
            raise ValueError("Need at least two positive-mass bootstrap draws.")
        draws = draws[good] / weights[good, None, None]
        draws -= draws.mean(axis=0)
        variance = np.einsum("bnm,bnm->nm", draws, draws) / (count - 1)
        for l in range(1, lmax + 1):
            co = slice(l * l + 1, (l + 1) ** 2, 2)
            si = slice(l * l + 2, (l + 1) ** 2, 2)
            cross[:, co] = np.einsum("bnm,bnm->nm", draws[:, :, co], draws[:, :, si]) / (count - 1)
    else:
        norm2 = np.sum(fractions**2)
        variance += raw * (norm2 * raw - 2 * first)
        for l in range(1, lmax + 1):
            co = slice(l * l + 1, (l + 1) ** 2, 2)
            si = slice(l * l + 2, (l + 1) ** 2, 2)
            cross[:, co] += (norm2 * raw[:, co] - first[:, co]) * raw[:, si] - first[:, si] * raw[:, co]
        variance *= len(fractions) / (len(fractions) - 1)
        cross *= len(fractions) / (len(fractions) - 1)
        # Cancellation in nearly constant modes can violate the Cauchy bound by roundoff.
        np.maximum(variance, 0, out=variance)
        for l in range(1, lmax + 1):
            co = slice(l * l + 1, (l + 1) ** 2, 2)
            si = slice(l * l + 2, (l + 1) ** 2, 2)
            limit = np.sqrt(variance[:, co]) * np.sqrt(variance[:, si])
            np.clip(cross[:, co], -limit, limit, out=cross[:, co])
    if not all(np.isfinite(a).all() for a in (raw, variance, cross)):
        raise ValueError("Non-finite projection statistics. Check mass and scale.")
    return {"raw": raw, "variance": variance, "cross": cross, "draw_count": np.array([count])}


def project_statistics(
    points: np.ndarray,
    mass: np.ndarray,
    scale: float,
    nmax: int,
    lmax: int,
    basis: str,
    *,
    bootstrap: int = 0,
    seed: int = 0,
    even_zonal: bool = False,
) -> dict[str, np.ndarray]:
    """Project once and estimate covariance of each real pair at fixed total mass.

    With c=sum(m_i f_i), the influence of row i is m_i(f_i-c/M).
    Accumulate its outer products via sufficient statistics, without forming
    an N by number-of-coefficients design. Alternatively use the same Poisson
    multiplicities for every mode and normalize each draw back to mass M.
    If every candidate uses only even zonal terms, preserve the full
    layout but skip all contributions to columns that will be discarded.
    """
    orders(nmax, lmax, "none", basis)
    core = basis == "plummer"
    raw = np.zeros((nmax + 1, (lmax + 1) ** 2))
    total = float(mass.sum())
    fractions = mass / total
    variance, cross, first = np.zeros_like(raw), np.zeros_like(raw), np.zeros_like(raw)
    rng = np.random.default_rng(seed)
    draws = np.zeros((bootstrap, *raw.shape))
    weights = np.zeros(bootstrap)
    angular = [_angular_norm(l)[:, None] for l in range(lmax + 1)]
    norms = np.array([[_inverse_norm(n, l, core) for n in range(nmax + 1)] for l in range(lmax + 1)])
    for start in range(0, len(points), 8192):
        block = slice(start, start + 8192)
        t, u, _ = _coordinates(points[block], scale, core)
        xi = 1 - 2 * t**2 if core else 1 - 2 * t
        if bootstrap:
            counts = rng.poisson(1.0, (len(t), bootstrap)).T.astype(float)
            weights += np.einsum("bi,i->b", counts, fractions[block])
        for l, q in enumerate(_solid(u, lmax, zonal=even_zonal)):
            if even_zonal and l % 2:
                continue
            width = 1 if even_zonal else 2 * l + 1
            columns = slice(l * l, l * l + width)
            harmonic = np.empty((width, len(t)))
            harmonic[0] = q[0].real
            harmonic[1::2] = q[1:].real
            harmonic[2::2] = q[1:].imag
            harmonic *= angular[l][:width]
            radial = radial_sequence(xi, _alpha(l, core), nmax)
            radial *= mass[block] * t
            radial *= norms[l, :, None]
            # These narrow products need no threaded BLAS.
            raw[:, columns] += np.einsum("ni,mi->nm", radial, harmonic)
            if bootstrap:
                # Limit temporary particle contributions to about 8 MiB.
                chunk = max(1, (1 << 20) // (len(harmonic) * len(t)))
                for j in range(0, len(radial), chunk):
                    rows = slice(j, j + chunk)
                    contribution = radial[rows, None, :] * harmonic[None, :, :]
                    draws[:, rows, columns] += np.einsum("bi,nmi->bnm", counts, contribution)
            else:
                first[:, columns] += np.einsum("ni,mi->nm", radial * fractions[block], harmonic)
                squared = radial**2
                variance[:, columns] += np.einsum("ni,mi->nm", squared, harmonic**2)
                if width > 1:
                    pairs = harmonic[1::2] * harmonic[2::2]
                    cross[:, l * l + 1 : (l + 1) ** 2 : 2] += np.einsum("ni,mi->nm", squared, pairs)
    return _sampling_covariance(raw, variance, cross, first, fractions, draws, weights, lmax)


def truncate(
    projection: dict[str, np.ndarray],
    nmax: int,
    lmax: int,
    symmetry: str,
    strength: float,
    protect: tuple[int | tuple[int, int, int], ...],
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Restrict to a nested subspace, then shrink each retained real pair together."""
    stats = {k: projection[k][: nmax + 1, : (lmax + 1) ** 2].copy() for k in ("raw", "variance", "cross")}
    raw, variance = stats["raw"], stats["variance"]
    if raw.shape != (nmax + 1, (lmax + 1) ** 2):
        raise ValueError("Truncation cannot increase either order.")
    gain = np.zeros_like(raw)
    protected = np.zeros(raw.shape, dtype=bool)
    power, noise = np.zeros_like(raw), np.zeros_like(raw)
    for l in range(lmax + 1):
        for m in range(l + 1):
            left = l * l + max(0, 2 * m - 1)
            retained = _real_modes(symmetry, l, m)
            stop = left + retained
            if m and retained == 1:
                stats["cross"][:, left] = 0
            for a in stats.values():
                a[:, stop : l * l + 2 * m + 1] = 0
            if stop == left:
                continue
            cols = slice(left, stop)
            power[:, cols] = np.sum(raw[:, cols] ** 2, axis=1, keepdims=True)
            noise[:, cols] = np.sum(variance[:, cols], axis=1, keepdims=True)
            gain[:, cols] = 1
            if m in protect:
                protected[:, cols] = True
            for mode in protect:
                if isinstance(mode, tuple) and mode[1:] == (l, m) and mode[0] <= nmax:
                    protected[mode[0], cols] = True
    protected[0, 0] = True
    stats.update(mode_filter(power, noise, strength, protected, gain))
    stats["draw_count"] = projection["draw_count"].copy()
    return raw * gain, stats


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


def scf_field(coefficients: np.ndarray, scale: float, gravity: float, backend: str, basis: str) -> ResolvedField:
    """Compile angular weights, then evaluate Phi and -grad Phi together in physical units."""
    lmax = int(np.sqrt(coefficients.shape[1])) - 1
    core = basis == "plummer"
    kernel = operation("scf_plummer_evaluate" if core else "scf_evaluate", backend)
    if kernel is not None:
        norms = np.concatenate([_angular_norm(l) for l in range(lmax + 1)])
        native_weights = np.ascontiguousarray((coefficients * norms).T)
        return ResolvedField(lambda points: kernel(points, native_weights, scale, gravity), ("native",))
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

    return ResolvedField(evaluate, ("numpy",))
