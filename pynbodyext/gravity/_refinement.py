"""One guarded P³M refinement. The root mesh always sees all supplied sources.

For pair weight w_i w_j, replace that fraction of the coarse short field
by the fine short field and a local mesh of (fine long - coarse long).
This is linear in mass. Neither the local region nor its periodic replicas
are treated as an independent sample of the parent universe.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.special import expn

from pynbodyext import _native
from pynbodyext.kernels.grids import _BATCH

from ._mesh import Mesh, mesh_bytes
from ._solver import MeshRefinement, Targets
from ._split import _long_self, _tail_mean, neighbours
from ._validation import integer, scalar
from .base import Gravity

if TYPE_CHECKING:
    from ._split import Hybrid


class Patch:
    """A fixed labelled source subset and a finer, image-padded mesh."""

    def __init__(self, parent: Hybrid, config: MeshRefinement):
        if not isinstance(config, MeshRefinement):
            raise TypeError("refinement must be a MeshRefinement.")
        self.centre = np.asarray(config.centre)
        if (
            self.centre.shape != (3,)
            or self.centre.dtype.kind not in "iuf"
            or np.ma.is_masked(config.centre)
            or not np.isfinite(self.centre).all()
        ):
            raise ValueError("refinement centre must be a finite 3-vector.")
        self.centre = self.centre.astype(float)
        self.width = scalar(config.width, "refinement width", positive=True)
        self.n = integer(config.mesh, "refinement mesh", 4, 4096)
        self.period = parent.box
        self.anchor = self.centre - self.period * np.rint(self.centre / self.period)
        # Disjoint periodic copies of the correction are farther than
        # the coarse cutoff from every point of nonzero weight.
        self.box = self.width + parent.cutoff
        root = parent.mesh
        self.root_n, self.charts, self.limit = root.n, len(root.shifts), root.limit
        if self.box >= self.period:
            raise ValueError("refinement width plus coarse cutoff must fit inside the parent box.")
        ratio = (self.box / self.n) / root.dx
        if ratio >= 1.0:
            raise ValueError("refinement must have smaller grid spacing than the parent mesh.")
        self.alpha = parent.alpha / ratio
        self.cutoff = parent.cutoff * ratio
        self.threads = parent.threads
        self.compact = parent.compact
        self.check_size(False)

        g = parent.gravity
        local, self.weights = self._chart(g.pos)
        keep = self.weights > 0
        if not keep.any():
            raise ValueError("refinement region contains no sources.")
        self.rank = np.full(len(keep), -1, dtype=np.int64)
        self.rank[keep] = np.arange(np.count_nonzero(keep))
        h = None if g.softening is None else g.softening[keep]
        if self.compact and h is not None:
            self.cutoff = max(self.cutoff, float(h.max()) / 0.9)
        if self.cutoff > self.box / 2:
            raise ValueError("refinement is too small to cover the compact softening support.")

        self.gravity = Gravity(local[keep], g.mass[keep] * self.weights[keep], h, g.tree_options.kernel, _borrow=True)
        self.cells = _native.GravityCells(self.gravity.pos, self.box, self.cutoff)
        self.mesh = Mesh(
            self.gravity,
            self.box,
            self.threads,
            isolated=False,
            mesh=self.n,
            split_scale=(0.5 / self.alpha, 0.5 / parent.alpha),
            origin=self.anchor - self.box / 2,
            assignment=root.assignment,
            compensate=root.compensate,
            interlace=root.interlace,
            fft_workers=root.workers,
            max_mesh_bytes=self.limit,
        )
        a, b = _long_self(self.box, self.alpha, parent.h)
        c, d = _long_self(self.box, parent.alpha, parent.h)
        self.mesh.self_phi, self.mesh.self_tidal = a - c, b - d
        self.constant = self._constant(parent)
        self.diagnostics = {
            "refinement_centre": tuple(self.centre.tolist()),
            "refinement_width": self.width,
            "refinement_mesh": self.n,
            "refinement_box": self.box,
            "refinement_sources": len(self.gravity.pos),
            "refinement_split_scale": 0.5 / self.alpha,
            "refinement_cutoff": self.cutoff,
            "mesh_peak_estimate": self.check_size(False),
        }

    def _constant(self, parent: Hybrid) -> float:
        # The difference of the two filtered long kernels has a finite
        # zero mode even though each component separately omits it.
        def mean(a: float) -> float:
            return float(np.pi * expn(2, (a * parent.h) ** 2) / (a**2 * self.box**3))

        diff = mean(self.alpha) - mean(parent.alpha)
        old_tail = _tail_mean(self.period, parent.alpha, parent.cutoff, parent.h)
        new_tail = _tail_mean(self.period, self.alpha, self.cutoff, parent.h)
        return float(self.gravity.mass.sum()) * (diff + old_tail - new_tail)

    def check_size(self, tidal: bool) -> int:
        need = mesh_bytes(self.root_n, self.charts, tidal) + mesh_bytes(self.n, self.charts, tidal)
        if self.limit is not None and need > self.limit:
            raise MemoryError(f"Combined refinement estimate {need} exceeds max_mesh_bytes={self.limit}.")
        return need

    def _chart(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Cubic core and a smooth, separable transition on each outer tenth."""
        out = np.empty(x.shape, dtype=float)
        weights = np.empty(len(x), dtype=float)
        for i in range(0, len(x), _BATCH):
            rows = slice(i, i + _BATCH)
            # Shift by whole parent periods only. Putting sub-ulp
            # pairs at the middle of the padded grid loses their separation.
            delta = np.subtract(x[rows], self.anchor, dtype=float)
            out[rows] = x[rows] - self.period * np.rint(delta / self.period)
            delta = out[rows] - self.anchor
            t = np.clip(5.0 - 10.0 * np.abs(delta) / self.width, 0.0, 1.0)
            v = t**4 * (35.0 - 84.0 * t + 70.0 * t * t - 20.0 * t**3)
            weights[rows] = np.clip(v.prod(axis=1), 0.0, 1.0)
        return out, weights

    def add(
        self, targets: Targets, out: tuple[np.ndarray, np.ndarray, np.ndarray], tidal: bool, diagnostics: dict[str, Any]
    ) -> np.ndarray:
        points, w = self._chart(targets.points)
        selected = w > 0.0
        diagnostics["refinement_targets"] = int(np.count_nonzero(selected)) + diagnostics.get("refinement_targets", 0)
        diagnostics["mesh_peak_estimate"] = self.check_size(tidal)
        if not selected.any():
            return w
        rows = None
        if targets.rows is not None:
            rows = targets.rows[selected]
            matched = rows >= 0
            rows[matched] = self.rank[rows[matched]]
        h = None if targets.lengths is None else targets.lengths[selected]
        if self.compact and h is not None and np.any(h > 0.9 * self.cutoff):
            raise ValueError("target_softening exceeds refined short-range support.")
        q = Targets(points[selected], rows, h, False)
        smooth = self.mesh.evaluate(q, tidal, {})
        short = neighbours(
            self.cells,
            self.gravity,
            q,
            box=self.box,
            alpha=self.alpha,
            cutoff=self.cutoff,
            threads=self.threads,
            tidal=tidal,
        )
        weight = w[selected]
        out[0][selected] += weight * (smooth[0] + short[0] + self.constant)
        out[1][selected] += weight[:, None] * (smooth[1] + short[1])
        if tidal:
            out[2][selected] += weight[:, None, None] * (smooth[2] + short[2])
        return w
