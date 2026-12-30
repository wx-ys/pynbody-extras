"""Represent a disk by azimuthal potential modes and a bicubic meridional interpolant."""

from typing import Any

import numpy as np
from scipy.interpolate import CubicSpline

from pynbodyext.kernels._orbit_units import GRAVITY, Field, operation, physical
from pynbodyext.kernels.gravity_options import check_order
from pynbodyext.util._integers import as_integer
from pynbodyext.util.arrays import increasing_edges, scalar_in_units

MAX_HARMONIC = 128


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
    if as_integer(mmax, "mmax", 0) > MAX_HARMONIC or as_integer(nphi, "nphi") <= 2 * mmax:
        raise ValueError(f"Require 0 <= mmax <= {MAX_HARMONIC} and nphi > 2*mmax.")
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


class GridTemplates:
    """Share unique Cartesian queries within a fit, independently of mass and solver."""

    def __init__(self) -> None:
        self._points: dict[tuple[bytes, bytes, int], np.ndarray] = {}
        self._remaining = 64 << 20
        self.created = 0

    def get(self, radii: np.ndarray, heights: np.ndarray, nphi: int) -> np.ndarray:
        """Store a single axis query per height, then full positive-radius rings."""
        key = (radii.tobytes(), heights.tobytes(), nphi)
        if key not in self._points:
            axis = np.zeros((len(heights), 3))
            axis[:, 2] = heights
            points = np.vstack((axis, grid_points(radii[1:], heights, nphi)))
            self.created += 1
            # Bound the extra memory retained between independent large grids.
            if points.nbytes <= self._remaining:
                self._points[key] = points
                self._remaining -= points.nbytes
            return points
        return self._points[key]


def sample(
    solver: Any,
    radii: np.ndarray,
    heights: np.ndarray,
    nphi: int,
    theta: float,
    threads: int,
    *,
    template: np.ndarray | None = None,
    method: str | None = None,
) -> np.ndarray:
    """Sample a prepared solver. An optional compact template folds coincident axis points."""
    grid = grid_points(radii, heights, nphi) if template is None else template
    method, theta, _ = sampling(method, theta, solver.tree_options.multipole_order)
    values = solver.solve(grid, method=method, theta=theta, threads=threads, quantities="potential").potential
    if not np.isfinite(values).all():
        raise ValueError("Non-finite cylindrical potential samples.")
    if template is None:
        return GRAVITY * values.reshape(len(radii), len(heights), nphi)
    nz = len(heights)
    ring = np.empty((len(radii), nz, nphi))
    ring[0] = GRAVITY * values[:nz, None]
    np.multiply(values[nz:].reshape(-1, nz, nphi), GRAVITY, out=ring[1:])
    return ring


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

    def evaluate_block(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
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

    # Advanced indexing gathers 4 x 4 doubles per real mode and point.
    # Keep this temporary below 16 MiB even for wide harmonic tables.
    block_size = max(1, (16 << 20) // (16 * coefficients.itemsize * table.shape[-1]))

    def evaluate(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if len(points) <= block_size:
            return evaluate_block(points)
        phi = np.empty(len(points))
        acc = np.empty(points.shape)
        for start in range(0, len(points), block_size):
            block = slice(start, start + block_size)
            phi[block], acc[block] = evaluate_block(points[block])
        return phi, acc

    return evaluate
