"""Independent double-precision checks of softened particle fields on small target samples."""

import numpy as np

from pynbodyext.kernels.orbit_units import GRAVITY


def _spline(u: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return -Phi, enclosed fraction / u³ and 4 pi rho in unit support radii.

    Integrate the two density polynomials over interior spheres and exterior
    shells separately. Use the regular central limit for coincident points.
    """
    a = u < 0.5
    b = (u >= 0.5) & (u < 1)
    outside = u >= 1
    enclosed = np.empty_like(u)
    density = np.zeros_like(u)
    outer = np.zeros_like(u)
    x = u[a]
    density[a] = 32 * (1 - 6 * x**2 + 6 * x**3)
    enclosed[a] = 32 * (1 / 3 - 6 * x**2 / 5 + x**3)
    outer[a] = 2.8 - 32 * (x**2 / 2 - 1.5 * x**4 + 1.2 * x**5)
    x = u[b]
    density[b] = 64 * (1 - x) ** 3
    enclosed[b] = 64 * (1 / 3 - 3 * x / 4 + 3 * x**2 / 5 - x**3 / 6) - 1 / (15 * x**3)
    outer[b] = 64 * ((1 - x) ** 4 / 4 - (1 - x) ** 5 / 5)
    enclosed[outside] = (1 / u[outside]) ** 3
    potential = enclosed * u**2 + outer
    potential[outside] = 1 / u[outside]
    return potential, enclosed, density


def particle_reference(
    xyz: np.ndarray,
    mass: np.ndarray,
    softening: float | np.ndarray,
    kernel: str,
    points: np.ndarray,
    *,
    derivatives: bool,
) -> tuple[np.ndarray, ...]:
    """Accumulate a blocked shell sum independently of tree traversal and native summation.

    The input chart uses kpc and Msol. Optionally include the density
    and potential Hessian of the same isotropic softening kernel.
    """
    phi = np.zeros(len(points))
    acc = np.zeros_like(points, dtype=float)
    rho = np.zeros(len(points))
    hess = np.zeros((len(points), 3, 3))
    eps = np.broadcast_to(softening, mass.shape)
    block = max(1, min(128, 65536 // len(xyz)))
    for start in range(0, len(points), block):
        rows = slice(start, start + block)
        size = 65536 // block
        for offset in range(0, len(mass), size):
            sources = slice(offset, offset + size)
            delta = xyz[sources] - points[rows, None, :]
            d2 = np.einsum("qsi,qsi->qs", delta, delta)
            h = eps[sources]
            m = mass[sources]
            if kernel == "plummer":
                inv = 1 / np.sqrt(d2 + h**2)
                potential = m * inv
                factor = potential * inv**2
                if derivatives:
                    density = 3 * factor * (h * inv) ** 2
            else:
                p, enclosed, density = _spline(np.sqrt(d2) / h)
                potential = p * (m / h)
                factor = enclosed * (m / h**3)
                density *= m / h**3
            phi[rows] -= potential.sum(axis=1)
            acc[rows] += np.einsum("qsi,qs->qi", delta, factor)
            if derivatives:
                rho[rows] += density.sum(axis=1) / (4 * np.pi)
                radial = np.divide(density - 3 * factor, d2, out=np.zeros_like(d2), where=d2 > 0)
                hess[rows] += factor.sum(axis=1)[:, None, None] * np.eye(3)
                hess[rows] += np.einsum("qsi,qsj,qs->qij", delta, delta, radial)
    result = (phi * GRAVITY, acc * GRAVITY)
    if derivatives:
        return (*result, rho, hess * GRAVITY)
    return result
