"""Uniform particle–mesh fields with adjoint assignment and explicit boundaries."""

from __future__ import annotations

from itertools import combinations_with_replacement
from threading import Lock
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy import fft

from pynbodyext.kernels.grids import grid_slices, real_fft_wavenumbers
from pynbodyext.kernels.neighbourhood import periodic_offset
from pynbodyext.util.deps import require_native_symbol

from ._validation import integer, real_array, worker_limit

if TYPE_CHECKING:
    from ._contract import Targets
    from .base import Gravity

_ORDERS = {"ngp": 1, "cic": 2, "tsc": 3, "pcs": 4}
_PAIRS = tuple(combinations_with_replacement(range(3), 2))
# Regular part at a point in a cubic lattice with the homogeneous mode removed.
_REGULAR = 2.837297479480619
_CUBE = 3 * np.log(2 + np.sqrt(3.0)) - np.pi / 2


def _periodic_kernel(
    n: int,
    dx: float,
    order: int,
    poisson: str,
    compensate: bool,
    split_scale: float | tuple[float, float] | None,
    plummer_h: float,
) -> np.ndarray:
    """Poisson multiplier on mass per grid node. Include the volume conversion."""
    if isinstance(split_scale, tuple):
        # Split both fields on the *same* padded lattice and transform
        # only their difference. The caller restores the finite zero mode.
        fine, coarse = split_scale
        delta = _periodic_kernel(n, dx, order, poisson, compensate, fine, plummer_h)
        delta -= _periodic_kernel(n, dx, order, poisson, compensate, coarse, plummer_h)
        return delta
    wave, _ = real_fft_wavenumbers((n,) * 3, np.full(3, dx), ("x", "y", "z"))
    k = wave if poisson == "spectral" else tuple(2 / dx * np.sin(0.5 * dx * q) for q in wave)
    kernel = k[0] ** 2 + k[1] ** 2 + k[2] ** 2
    kernel[0, 0, 0] = np.inf
    np.reciprocal(kernel, out=kernel)
    kernel *= -4 * np.pi / dx**3
    if split_scale is not None and plummer_h:
        from ._screening import radial_integral

        # One common Plummer pair length changes the Gaussian filter.
        # Evaluate the radial transform once per squared mode number.
        step = 2 * np.pi / (n * dx)
        indices = [np.rint((q / step) ** 2).astype(np.int32) for q in wave]
        u = np.arange(1, 3 * (n // 2) ** 2 + 1) * (step * split_scale) ** 2
        z = np.array([(0.5 * plummer_h / split_scale) ** 2])
        window = np.r_[0.0, u * radial_integral(u, z)[0]]
        kernel *= window[indices[0] + indices[1] + indices[2]]
    for q in wave:
        if split_scale is not None and not plummer_h:
            kernel *= np.exp(-((q * split_scale) ** 2))
        if compensate:
            # Both scatter and gather convolve by the same cardinal B-spline.
            kernel /= np.sinc(q * dx / (2 * np.pi)) ** (2 * order)
    return kernel


def _symbols(n: int, dx: float, method: str) -> tuple[tuple[np.ndarray, ...], tuple[np.ndarray, ...]]:
    """First derivative and negative diagonal second-derivative symbols."""
    wave, odd = real_fft_wavenumbers((n,) * 3, np.full(3, dx), ("x", "y", "z"))
    if method == "centered":
        return tuple(np.sin(q * dx) / dx for q in odd), tuple((2 * np.sin(q * dx / 2) / dx) ** 2 for q in wave)
    return odd, tuple(q * q for q in wave)


def _isolated_kernel(n: int, dx: float, component: int) -> np.ndarray:
    """Free-space convolution on a padded cube with a cell average at the origin."""
    axis = np.fft.fftfreq(n) * (n * dx)
    r = np.ix_(axis, axis, axis)
    radius2 = r[0] ** 2 + r[1] ** 2 + r[2] ** 2
    radius2[0, 0, 0] = 1.0
    if component == 0:
        np.sqrt(radius2, out=radius2)
        np.reciprocal(radius2, out=radius2)
        radius2 *= -1
        radius2[0, 0, 0] = -_CUBE / dx
        return radius2
    if component <= 3:
        np.power(radius2, -1.5, out=radius2)
        radius2 *= -r[component - 1]
        return radius2
    i, j = _PAIRS[component - 4]
    tensor = 3 * r[i] * r[j] / radius2
    if i == j:
        tensor -= 1
    np.power(radius2, -1.5, out=radius2)
    tensor *= radius2
    tensor[0, 0, 0] = -4 * np.pi / (3 * dx**3) if i == j else 0.0
    return tensor


def mesh_bytes(n: int, charts: int, tidal: bool, *, potential_only: bool = False) -> int:
    """Estimate retained fields plus real and complex FFT scratch arrays."""
    channels = 1 if potential_only else (10 if tidal else 4)
    return int(8 * n**3 * (channels * charts + 8))


class Mesh:
    """FFT Poisson field with a shared conservative scatter/gather and lazy tides."""

    def __init__(
        self,
        gravity: Gravity,
        box: float,
        threads: int,
        *,
        isolated: bool,
        mesh: int = 64,
        assignment: str = "tsc",
        origin: Any = None,
        poisson: str = "spectral",
        gradient: str | None = None,
        compensate: bool | None = None,
        interlace: bool = False,
        fft_workers: int | None = None,
        max_mesh_bytes: int | None = 2**31,
        split_scale: float | tuple[float, float] | None = None,
    ):
        self.gravity = gravity
        self.box = box
        self.threads = threads
        self.workers = max(1, threads) if fft_workers is None else worker_limit(fft_workers, "fft_workers", 1)
        self.mesh = integer(mesh, "mesh", 4, 2043 if isolated else 4096)
        self.dx = box / self.mesh
        self.isolated = isolated
        self.n = 2 * (self.mesh + 5) if isolated else self.mesh
        self.shape = (self.n,) * 3
        self.origin = real_array(origin, "origin").astype(float, copy=False) if origin is not None else np.zeros(3)
        if self.origin.shape != (3,) or not np.isfinite(self.origin).all():
            raise ValueError("origin must be a finite 3-vector in source units.")
        self.origin = self.origin.copy()
        if assignment not in _ORDERS:
            raise ValueError("assignment must be ngp, cic, tsc or pcs.")
        self.assignment, self.interlace = assignment, interlace
        self.order = _ORDERS[assignment]
        if not isinstance(interlace, bool) or (compensate is not None and not isinstance(compensate, bool)):
            raise ValueError("interlace and compensate must be booleans.")
        if gradient is None:
            gradient = "analytic" if isolated else "spectral"
        if compensate is None:
            compensate = split_scale is not None
        self.potential_only = gradient == "potential"
        if self.potential_only and assignment != "pcs":
            raise ValueError("Differentiating the sampled potential requires assignment='pcs' for continuous tides.")
        if isolated:
            if (
                compensate
                or interlace
                or poisson != "spectral"
                or gradient not in ("analytic", "potential")
                or split_scale is not None
            ):
                raise ValueError("Isolated PM uses a padded analytic Green function without periodic options.")
        elif poisson not in ("spectral", "discrete") or gradient not in ("spectral", "centered", "potential"):
            raise ValueError("Periodic PM requires spectral/discrete poisson and spectral/centered/potential gradient.")
        if split_scale is not None and (poisson != "spectral" or gradient not in ("spectral", "potential")):
            raise ValueError("A matched Gaussian split requires spectral poisson and a spectral or potential gradient.")
        if gravity.softening is not None and np.any(gravity.softening) and split_scale is None:
            raise ValueError("PM spatial resolution is set by assignment. Use a split solver for particle softening.")
        self.split_scale = split_scale
        self.gradient, self.poisson, self.compensate = gradient, poisson, compensate
        self.shifts = (0.0, 0.5) if interlace else (0.0,)
        self.limit = None if max_mesh_bytes is None else integer(max_mesh_bytes, "max_mesh_bytes", 1, 2**63 - 1)
        self._check_size(False)
        self.self_phi = 0.0 if isolated else _REGULAR / box
        self.self_tidal = 0.0 if isolated else 4 * np.pi / (3 * box**3)
        self._tides: tuple[list[np.ndarray], np.ndarray] | None = None
        self._lock = Lock()
        self.fields, self.response = self._build(False)
        self.diagnostics: dict[str, Any] = {
            "mesh": self.mesh,
            "fft_shape": self.shape,
            "dx": self.dx,
            "origin": tuple(self.origin.tolist()),
            "assignment": assignment,
            "poisson": "free_space" if isolated else poisson,
            "gradient": gradient,
            "mesh_force_antisymmetric": not self.potential_only,
            "mesh_channels_used": 1 if self.potential_only else 4,
            "compensate": compensate,
            "interlace": interlace,
            "fft_workers": self.workers,
            "mesh_peak_estimate": self._bytes(False),
            "mean_density": None if isolated else float(np.sum(gravity.mass, dtype=float)) / box**3,
        }

    def _bytes(self, tidal: bool) -> int:
        return mesh_bytes(self.n, len(self.shifts), tidal, potential_only=self.potential_only)

    def _check_size(self, tidal: bool) -> None:
        if self.limit is not None and self._bytes(tidal) > self.limit:
            raise MemoryError(f"Estimated mesh requirement {self._bytes(tidal)} exceeds max_mesh_bytes={self.limit}.")

    def _points(self, positions: np.ndarray, shift: float) -> np.ndarray:
        xyz = np.asarray(positions, dtype=float)
        if self.isolated:
            xyz = xyz - self.origin
            if np.any(xyz < 0.0) or np.any(xyz > self.box):
                raise ValueError("Isolated PM needs all positions inside [origin, origin + box_size].")
            return xyz / self.dx + 2.0
        # A distant origin can erase resolved subcell phases if the
        # raw positions are subtracted before reducing modulo the box.
        if self.origin.any():
            xyz = periodic_offset(xyz, self.origin, self.box)
        return np.remainder(xyz, self.box) / self.dx - shift

    def _deposit(self, shift: float) -> np.ndarray:
        grid = np.zeros(self.shape)
        g = self.gravity
        deposit = require_native_symbol("gravity_deposit")
        for rows in grid_slices(len(g.pos)):
            deposit(self._points(g.pos[rows], shift), g.mass[rows], grid, self.order)
        return grid

    def _inverse(self, modes: np.ndarray) -> np.ndarray:
        return fft.irfftn(modes, s=self.shape, workers=self.workers, overwrite_x=True)

    def _build(self, tidal: bool) -> tuple[list[np.ndarray], np.ndarray]:
        self._check_size(tidal)
        channels = 1 if self.potential_only else (6 if tidal else 4)
        response = np.empty((3 if tidal else 1, 4, 4, 4))
        fields: list[np.ndarray] = []
        if not self.isolated:
            lengths = self.gravity.softening
            plummer_h = (
                float(lengths[0])
                if (lengths is not None and len(lengths) and self.gravity.tree_options.kernel.name == "Plummer")
                else 0.0
            )
            kernel = _periodic_kernel(
                self.n, self.dx, self.order, self.poisson, self.compensate, self.split_scale, plummer_h
            )
            if not self.potential_only:
                odd, second = _symbols(self.n, self.dx, self.gradient)
            if not tidal:
                response[0] = self._inverse(kernel.astype(complex))[:4, :4, :4]
        for shift in self.shifts:
            # Reuse one transform for the whole batch. A second grid at half a
            # cell averages the odd aliases of the full scatter/gather operator.
            modes = fft.rfftn(self._deposit(shift), workers=self.workers)
            grid = np.empty((channels, *self.shape))
            if self.isolated:
                for j in range(channels):
                    real = _isolated_kernel(self.n, self.dx, j + 4 if tidal else j)
                    if not tidal and j == 0:
                        response[0] = real[:4, :4, :4]
                    if tidal and j in (0, 3, 5):
                        response[_PAIRS[j][0]] = real[:4, :4, :4]
                    symbol = fft.rfftn(real, workers=self.workers)
                    del real
                    symbol *= modes
                    grid[j] = self._inverse(symbol)
            elif tidal:
                modes *= kernel
                for j, (a, b) in enumerate(_PAIRS):
                    multiplier = second[a] if a == b else odd[a] * odd[b]
                    grid[j] = self._inverse(modes * multiplier)
                    if a == b and shift == 0:
                        response[a] = self._inverse((kernel * multiplier).astype(complex))[:4, :4, :4]
            else:
                modes *= kernel
                if not self.potential_only:
                    for j, q in enumerate(odd):
                        grid[j + 1] = self._inverse(modes * (-1j * q))
                grid[0] = self._inverse(modes)
            del modes
            fields.append(grid)
        return fields, response

    def _read(self, xyz: np.ndarray, grid: np.ndarray, diagonal: bool, tidal: bool) -> np.ndarray:
        sample = require_native_symbol("gravity_sample")
        if not self.potential_only:
            return sample(xyz, grid, self.order, diagonal, self.threads)
        field = sample(xyz, grid, self.order, diagonal, self.threads, 2 if tidal else 1)
        # Native derivatives are with respect to cell coordinates.
        field[:, 1:4] /= -self.dx
        if tidal:
            field[:, 4:] /= -(self.dx**2)
        return field

    def _matched(self, rows: np.ndarray | None) -> tuple[slice | np.ndarray, np.ndarray] | None:
        """Select the discrete diagonal. A complete self query needs no boolean gathers."""
        if rows is None:
            return None
        keep = rows >= 0
        if not keep.any():
            return None
        index = slice(None) if keep.all() else keep
        return index, self.gravity.mass[rows[index]]

    def _sample(
        self,
        data: list[np.ndarray],
        response: np.ndarray,
        points: tuple[np.ndarray, ...],
        diagonal: tuple[slice | np.ndarray, np.ndarray] | None,
        tidal: bool,
    ) -> np.ndarray:
        values = None
        for xyz, grid in zip(points, data, strict=True):
            batch = self._read(xyz, grid, False, tidal)
            if diagonal is not None:
                # Remove both assignment windows at this subcell phase
                # before restoring the analytic regular lattice part.
                match, m = diagonal
                own = self._read(xyz[match], response, True, tidal)
                if self.potential_only:
                    # A derivative of the gather weights does not have
                    # odd pair symmetry. Subtract all components of the
                    # diagonal including its subcell force and shear.
                    own[:, 0] -= self.self_phi
                    if tidal:
                        own[:, (4, 7, 9)] -= self.self_tidal
                    batch[match] -= m[:, None] * own
                elif tidal:
                    for j, k in enumerate((0, 3, 5)):
                        batch[match, k] += m * (self.self_tidal - own[:, j])
                else:
                    batch[match, 0] += m * (self.self_phi - own[:, 0])
            if values is None:
                values = batch
            else:
                values += batch
        assert values is not None
        if len(data) > 1:
            values /= len(data)
        return values

    def evaluate(
        self, targets: Targets, tidal: bool, diagnostics: dict[str, Any]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self.split_scale is None and targets.lengths is not None and targets.lengths.any():
            raise ValueError("Pure PM cannot apply target_softening. Use a split solver.")
        if tidal:
            diagnostics["mesh_peak_estimate"] = self._bytes(True)
        tides = None
        if tidal and not self.potential_only:
            diagnostics["mesh_channels_used"] = 10
            with self._lock:
                if self._tides is None:
                    self._tides = self._build(True)
                tides = self._tides

        # Only bound the gather scratch. Keep the caller's target batch
        # intact for symmetric and dual-tree short-range interactions.
        n = len(targets.points)
        phi = np.empty(n)
        acc = np.empty((n, 3))
        tensor = np.empty((n if tidal else 0, 3, 3))
        for rows in grid_slices(n):
            # Reuse the same reduced phases and matched rows for all
            # channels, including the half-cell interlaced grid.
            xyz = self._points(targets.points[rows], 0.0)
            points = tuple(xyz if not shift else xyz - shift for shift in self.shifts)
            diagonal = self._matched(None if targets.rows is None else targets.rows[rows])
            data = self._sample(self.fields, self.response, points, diagonal, tidal and self.potential_only)
            phi[rows], acc[rows] = data[:, 0], data[:, 1:4]
            if tidal:
                components = data[:, 4:] if tides is None else self._sample(*tides, points, diagonal, True)
                for j, (a, b) in enumerate(_PAIRS):
                    tensor[rows, a, b] = tensor[rows, b, a] = components[:, j]
        return phi, acc, tensor
