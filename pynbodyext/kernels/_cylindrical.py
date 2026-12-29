"""Represent a disk by azimuthal potential modes and a bicubic meridional interpolant."""

from typing import Any

import numpy as np
from scipy.interpolate import CubicSpline

from pynbodyext.kernels._orbit_units import Field, operation, physical
from pynbodyext.kernels.gravity_options import check_order
from pynbodyext.util._integers import as_integer
from pynbodyext.util.arrays import increasing_edges, scalar_in_units


def check_kernel(kernel: str) -> None:
    """Require an explicit softened force law before using the particle solver."""
    if not isinstance(kernel, str) or kernel not in ("plummer", "spline"):
        raise ValueError("kernel must be plummer or spline.")


def sampling(method: str | None, theta: float | None, order: int) -> tuple[str, float, int]:
    """Keep the legacy theta switch for callers that omit method."""
    angle = (0.5 if method in ("tree", "fmm") else 0.0) if theta is None else scalar_in_units(theta, None, "theta")
    if method is None:
        method = "tree" if angle else "direct"
    check_order(method, order, isolated=True)
    if angle < 0 or (method == "direct" and angle != 0):
        raise ValueError("theta must be nonnegative and zero for direct sampling.")
    return method, angle, int(order)


def check_grid(radii: np.ndarray, heights: np.ndarray, mmax: int, nphi: int, softening: float) -> None:
    """Require an axis, a midplane, unaliased retained orders and softened grid samples."""
    if radii.ndim != 1 or heights.ndim != 1:
        raise ValueError("radii and heights must be one-dimensional.")
    increasing_edges(radii, "radii")
    increasing_edges(heights, "heights")
    if len(radii) < 4 or radii[0] != 0 or len(heights) < 4 or not heights[0] < 0 < heights[-1]:
        raise ValueError("Use at least four knots per axis, radii starting at zero and heights spanning zero.")
    if as_integer(mmax, "mmax", 0) > 32 or as_integer(nphi, "nphi") <= 2 * mmax:
        raise ValueError("Require 0 <= mmax <= 32 and nphi > 2*mmax.")
    if not np.isfinite(softening) or softening <= 0:
        raise ValueError("softening must be a positive length.")


def settings(
    radii: Any,
    heights: Any,
    softening: Any,
    mmax: int,
    nphi: int,
    theta: float,
    threads: int,
    context: dict[str, float] | None = None,
) -> tuple[np.ndarray, np.ndarray, float, int, int, float, int]:
    """Normalize physical knots and verify sampling options for both entry points."""
    if context is None:
        context = {}
    r = physical(radii, "kpc", "radii", context).copy()
    z = physical(heights, "kpc", "heights", context).copy()
    eps = scalar_in_units(softening, "kpc", "softening", **context)
    nphi, mmax = as_integer(nphi, "nphi"), as_integer(mmax, "mmax", 0)
    check_grid(r, z, mmax, nphi, eps)
    threads = as_integer(threads, "threads", 0)
    theta = scalar_in_units(theta, None, "theta")
    if theta < 0:
        raise ValueError("theta must be nonnegative.")
    return r, z, eps, mmax, nphi, theta, threads


def grid_points(radii: np.ndarray, heights: np.ndarray, nphi: int) -> np.ndarray:
    """Lay out periodic azimuth as the fastest grid dimension."""
    phase = np.arange(nphi) * (2 * np.pi / nphi)
    r = radii[:, None, None]
    return np.stack(np.broadcast_arrays(r * np.cos(phase), r * np.sin(phase), heights[None, :, None]), axis=-1).reshape(
        -1, 3
    )


def modes(values: np.ndarray, mmax: int) -> np.ndarray:
    """Pack the mean and consecutive (cos, sin) pairs on each (R, z) ring."""
    ft = np.fft.rfft(values, axis=-1, norm="forward")
    table = np.empty((*values.shape[:2], 2 * mmax + 1))
    table[..., 0] = ft[..., 0].real
    table[..., 1::2] = 2 * ft[..., 1 : mmax + 1].real
    table[..., 2::2] = -2 * ft[..., 1 : mmax + 1].imag
    table[0, :, 1:] = 0
    return table


def _poly(axis: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    i = np.searchsorted(axis, x, side="right").clip(1, len(axis) - 1) - 1
    d = x - axis[i]
    return (
        i,
        np.column_stack((d**3, d**2, d, np.ones_like(d))),
        np.column_stack((3 * d**2, 2 * d, np.ones_like(d), np.zeros_like(d))),
    )


def cylindrical_field(radii: np.ndarray, heights: np.ndarray, table: np.ndarray, backend: str) -> Field:
    """Compile one tensor product spline and evaluate its analytic derivatives."""
    mmax = table.shape[-1] // 2
    order = np.arange(1, mmax + 1)
    # Only m=1 can have nonzero radial slope at the origin. Its odd
    # continuation has zero second derivative there.
    slope = np.zeros_like(table[0])
    if mmax:
        first = CubicSpline(radii, table[..., 1:3], bc_type=((2, slope[:, 1:3]), "not-a-knot"))
        slope[:, 1:3] = first(0.0, 1)
    radial = CubicSpline(radii, table, bc_type=((1, slope), "not-a-knot"))
    coefficients = CubicSpline(heights, radial.c, axis=2).c
    kernel = operation("cylindrical_evaluate", backend)
    if kernel is not None:
        cells = np.ascontiguousarray(coefficients.transpose(1, 3, 0, 2, 4))
        return lambda points: kernel(points, radii, heights, cells)

    def evaluate(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x, y, z = points.T
        r = np.hypot(x, y)
        if np.any((r > radii[-1]) | (z < heights[0]) | (z > heights[-1])):
            raise ValueError("Position outside the cylindrical spline domain. Enlarge the fitted grid.")
        ir, rp, drp = _poly(radii, r)
        iz, zp, dzp = _poly(heights, z)
        coeff = coefficients[:, iz, :, ir]
        v = np.einsum("ni,nijm,nj->nm", zp, coeff, rp)
        dr = np.einsum("ni,nijm,nj->nm", zp, coeff, drp)
        dz = np.einsum("ni,nijm,nj->nm", dzp, coeff, rp)
        angle = np.arctan2(y, x)
        phase = angle[:, None] * order
        weights = np.ones_like(v)
        weights[:, 1::2], weights[:, 2::2] = np.cos(phase), np.sin(phase)
        phi = np.einsum("ij,ij->i", weights, v)
        ar = -np.einsum("ij,ij->i", weights, dr)
        az = -np.einsum("ij,ij->i", weights, dz)
        torque = ((weights[:, 2::2] * v[:, 1::2] - weights[:, 1::2] * v[:, 2::2]) * order).sum(axis=1)
        at = np.divide(torque, r, out=np.zeros_like(r), where=r > 0)
        cos, sin = np.cos(angle), np.sin(angle)
        acc = np.column_stack((ar * cos - at * sin, ar * sin + at * cos, az))
        if mmax:
            acc[r == 0, :2] = -dr[r == 0, 1:3]
        return phi, acc

    return evaluate
