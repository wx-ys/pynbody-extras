"""Periodic Green function for a cubic box, with independent Ewald sums."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.special import expn

from pynbodyext import _native

from ._validation import scalar

if TYPE_CHECKING:
    from ._hierarchy import Hierarchy
    from ._solver import Targets
    from .base import Gravity

# Limit complex scratch to a few blocks of 8 MiB, even for mixed lengths.
_BLOCK = 524288


def _integral(u: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Return integral from 1 to infinity of exp(-u t - z/t) dt for each (z, u).

    A Plummer pair has q² = r² + h². Splitting the Gaussian integral for
    1/q introduces z = (alpha h)² and u = k²/(4 alpha²). Expanding exp(-z/t)
    uses generalized exponential integrals, with a direct positive quadrature
    for large z to avoid cancellation.
    """
    if not z.any():
        return np.broadcast_to(np.exp(-u) / u, (len(z), len(u)))
    result = np.empty((len(z), len(u)))
    small = z <= 1
    if small.any():
        zs = z[small, None]
        series = np.broadcast_to(np.exp(-u) / u, (len(zs), len(u))).copy()
        factor = np.ones_like(zs)
        for order in range(1, 21):
            factor *= -zs / order
            series += factor * expn(order, u)
            if np.max(np.abs(factor)) < 1e-17:
                break
        result[small] = series
    if not small.all():
        from scipy.integrate import quad_vec

        large = z[~small, None]

        def integrand(x: float) -> np.ndarray:
            return np.exp(-u / x - large * x) / x**2

        result[~small] = quad_vec(integrand, 0, 1, epsabs=1e-16, epsrel=2e-14)[0]
    return result


def _wavenumbers(box: float, alpha: float, tail: float) -> tuple[np.ndarray, np.ndarray]:
    """Use one member of each conjugate pair, excluding the zero mode."""
    limit = alpha * box * tail / np.pi
    if limit > 80:
        raise ValueError("Ewald reciprocal radius is too large. Increase split_scale.")
    n = int(limit)
    i, j, k = np.ogrid[0 : n + 1, -n : n + 1, -n : n + 1]
    half = (i > 0) | ((i == 0) & ((j > 0) | ((j == 0) & (k > 0))))
    index = np.argwhere(half & (i * i + j * j + k * k <= limit**2)) - [0, n, n]
    shell = np.sum(index * index, axis=1)
    return np.ascontiguousarray(index, dtype=np.int32), shell


class Background:
    """Mean of the real-space kernel for max(source length, target length)."""

    def __init__(self, gravity: Gravity, box: float, alpha: float):
        self.alpha = alpha
        self.scale = np.pi / (alpha**2 * box**3)
        self.spline = gravity.tree_options.kernel.name == "Spline"
        self.mass = float(np.sum(gravity.mass, dtype=float))
        h = gravity.softening
        if h is None or not len(h) or h.min() == h.max():
            self.h = np.array([float(h[0]) if h is not None and len(h) else 0.0])
            m = np.array([self.mass])
        else:
            indices = np.argsort(h)
            self.h = np.asarray(h[indices], dtype=float)
            m = np.asarray(gravity.mass[indices], dtype=float)
        self.prefix = np.r_[0.0, np.cumsum(m)]
        self.suffix = np.r_[np.cumsum((m * self.mean(self.h))[::-1])[::-1], 0.0]

    def mean(self, h: np.ndarray) -> np.ndarray:
        """Subtract 3 pi h²/20V for the compact spline's potential deficit."""
        z = (self.alpha * h) ** 2
        return self.scale * (1 - 0.15 * z if self.spline else expn(2, z))

    def __call__(self, lengths: np.ndarray | None) -> float | np.ndarray:
        if lengths is None or self.h[0] >= np.max(lengths, initial=0.0):
            return float(self.suffix[0])
        indices = np.searchsorted(self.h, lengths, side="right")
        return self.suffix[indices] + self.prefix[indices] * self.mean(lengths)


def _phase(points: np.ndarray, wave: np.ndarray) -> np.ndarray:
    # Three-term dot products need no independently threaded BLAS worker pool.
    angle = np.einsum("ij,kj->ik", points, wave)
    return np.cos(angle) + 1j * np.sin(angle)


class Spectrum:
    """Direct reciprocal sum with cached structure factors and no mesh.

    A compact spline differs from Newtonian only in real space. For
    Plummer, sort by source h once and split the modes at each target
    floor. A prefix of unweighted modes and suffix of weighted modes
    suffice even when every particle has a different length.
    """

    def __init__(self, g: Gravity, box: float, alpha: float, tail: float, threads: int):
        self.box = box
        self.alpha = alpha
        index, self.shell = _wavenumbers(box, alpha, tail)
        self.wave = index * (2 * np.pi / box)
        self.threads = threads
        self.scale = 2 * np.pi / (alpha**2 * box**3)
        self.u = (np.pi / (alpha * box)) ** 2
        self.plummer = g.tree_options.kernel.name == "Plummer"
        self.groups: np.ndarray | None
        if self.plummer and g.softening is not None and len(g.pos):
            self.h, self.groups = np.unique(np.asarray(g.softening, dtype=float), return_inverse=True)
            self.groups = self.groups.reshape(-1)
        else:
            self.h, self.groups = np.zeros(1), None
        self.points = np.remainder(np.asarray(g.pos, dtype=float), box)
        self.mass = np.asarray(g.mass, dtype=float)
        self.width = max(1, min(2048, _BLOCK // len(self.h)))
        # Cache up to 64 MiB of grouped coefficients. Above that stream tiles.
        cache = len(self.wave) * len(self.h) <= 8 * _BLOCK
        self.blocks: list[tuple[slice, tuple[np.ndarray, np.ndarray] | None]] = []
        self.modes: dict[int, Any] = {}
        for start in range(0, len(self.wave), self.width):
            tile = slice(start, start + self.width)
            if len(self.h) == 1:
                self.modes[start] = _native.GravityModes(index[tile], box)
            self.blocks.append((tile, self._coefficients(tile) if cache else None))
        if cache:
            self.points = np.empty((0, 3))
            self.mass = np.empty(0)
            self.groups = None

    def weights(self, tile: slice, h: np.ndarray) -> np.ndarray:
        shell, index = np.unique(self.shell[tile], return_inverse=True)
        lengths, rows = np.unique(h, return_inverse=True)
        values = _integral(self.u * shell, (self.alpha * lengths) ** 2)
        return self.scale * values[rows[:, None], index]

    def _coefficients(self, tile: slice) -> tuple[np.ndarray, np.ndarray]:
        wave = self.wave[tile]
        groups = np.zeros((len(self.h), len(wave)), dtype=complex)
        if len(self.h) == 1:
            groups[0] = self.modes[tile.start].project(self.points, self.mass, self.threads)
        else:
            assert self.groups is not None
            step = max(1, _BLOCK // len(wave))
            for start in range(0, len(self.points), step):
                rows = slice(start, start + step)
                terms = _phase(self.points[rows], -wave)
                terms *= self.mass[rows, None]
                np.add.at(groups, self.groups[rows], terms)
        weighted = groups * self.weights(tile, self.h)
        return np.cumsum(groups, axis=0), np.cumsum(weighted[::-1], axis=0)[::-1]

    def _at_floors(self, tile: slice, coeff: tuple[np.ndarray, np.ndarray], floors: np.ndarray | None) -> np.ndarray:
        prefix, suffix = coeff
        if not self.plummer or floors is None or np.max(floors, initial=0.0) <= self.h[0]:
            return suffix[0]
        idx = np.searchsorted(self.h, floors, side="right")
        result = self.weights(tile, floors) * prefix[np.maximum(idx - 1, 0)]
        result[idx == 0] = 0
        mask = idx < len(self.h)
        result[mask] += suffix[idx[mask]]
        return result

    def add(self, target: Targets, phi: np.ndarray, acc: np.ndarray, tidal: np.ndarray) -> None:
        points = np.remainder(np.asarray(target.points, dtype=float), self.box)
        common = bool(self.modes) and (
            not self.plummer or target.lengths is None or np.max(target.lengths, initial=0.0) <= self.h[0]
        )
        for tile, cached in self.blocks:
            coeff = cached if cached is not None else self._coefficients(tile)
            if common:
                values = self.modes[tile.start].evaluate(points, coeff[1][0], self.threads, bool(len(tidal)))
                phi += values[0]
                acc += values[1]
                if len(tidal):
                    tidal += values[2]
                continue
            wave = self.wave[tile]
            step = max(1, _BLOCK // len(wave))
            for start in range(0, len(points), step):
                rows = slice(start, start + step)
                mode = _phase(points[rows], wave)
                floors = None if target.lengths is None else target.lengths[rows]
                mode *= self._at_floors(tile, coeff, floors)
                phi[rows] -= mode.real.sum(axis=1)
                acc[rows] -= np.einsum("ij,jk->ik", mode.imag, wave)
                if len(tidal):
                    pairs = wave[:, :, None] * wave[:, None, :]
                    tidal[rows] -= np.einsum("ij,jkl->ikl", mode.real, pairs)


class Ewald:
    """Combine screened image pairs, regular self interaction and reciprocal modes."""

    def __init__(
        self,
        gravity: Gravity,
        box: float,
        threads: int,
        split_scale: float | None,
        tolerance: float,
        hierarchy: Hierarchy | None,
    ):
        self.hierarchy = hierarchy
        self.gravity, self.box, self.threads = gravity, box, threads
        if not 1e-15 <= scalar(tolerance, "tolerance") <= 0.01:
            raise ValueError("Ewald tolerance must be in [1e-15, 0.01].")
        self.scale = box / 12 if split_scale is None else scalar(split_scale, "split_scale", positive=True)
        self.alpha = 0.5 / self.scale
        tail = np.sqrt(6 - np.log(tolerance))
        self.cutoff = tail / self.alpha
        self.compact = gravity.tree_options.kernel.name == "Spline"
        if self.compact and gravity.softening is not None:
            self.cutoff = max(self.cutoff, float(np.max(gravity.softening, initial=0.0)))
        if self.cutoff > 32 * box:
            raise ValueError("Ewald real-space radius is too large. Reduce split_scale or softening.")
        self.background = Background(gravity, box, self.alpha)
        self.spectrum = Spectrum(gravity, box, self.alpha, tail, threads)
        self.diagnostics: dict[str, Any] = {
            "split_scale": self.scale,
            "tolerance": tolerance,
            "real_cutoff": self.cutoff,
            "conjugate_pairs": len(self.spectrum.wave),
            "mean_density": self.background.mass / box**3,
        }

    def evaluate(
        self, targets: Targets, tidal: bool, diagnostics: dict[str, Any]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        g = self.gravity
        cutoff = self.cutoff
        if self.compact and targets.lengths is not None:
            cutoff = max(cutoff, float(np.max(targets.lengths, initial=0.0)))
        if self.hierarchy is not None:
            phi, acc, tensor = self.hierarchy.evaluate(
                targets, tidal, diagnostics, alpha=self.alpha, cutoff=cutoff, taper=False
            )
        else:
            phi, acc, tensor = _native.particle_field(
                g.pos,
                g.mass,
                g.softening,
                g.tree_options.kernel.value,
                targets.points,
                targets.rows,
                targets.lengths,
                self.box,
                self.threads,
                tidal,
                self.alpha,
                cutoff,
            )
        phi += self.background(targets.lengths)
        self.spectrum.add(targets, phi, acc, tensor)
        return phi, acc, tensor
