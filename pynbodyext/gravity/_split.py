"""One periodic long field and its matching short-range solver."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from pynbodyext import _native

from ._mesh import Mesh
from ._screening import Background, long_self, neighbours, tail_mean
from ._validation import integer, scalar

if TYPE_CHECKING:
    from ._contract import MeshRefinement, Targets
    from ._hierarchy import Hierarchy
    from .base import Gravity


class Hybrid:
    """One periodic long field and one short solver, without a second Ewald force."""

    def __init__(
        self,
        gravity: Gravity,
        box: float,
        threads: int,
        split_scale: float | None,
        tolerance: float | None,
        hierarchy: Hierarchy | None,
        *,
        mesh: int = 64,
        cutoff: float | None = None,
        refinement: MeshRefinement | None = None,
        **options: Any,
    ):
        if refinement is not None and options.get("gradient") == "potential":
            raise ValueError(
                "A weighted refinement holds patch weights fixed and cannot differentiate the total potential."
            )
        self.gravity, self.threads, self.box = gravity, threads, box
        mesh = integer(mesh, "mesh", 4, 4096)
        dx = box / mesh
        scale = 1.25 * dx if split_scale is None else scalar(split_scale, "split_scale", positive=True)
        if scale < 0.5 * dx:
            raise ValueError("Resolve split_scale with at least half a mesh spacing.")
        if tolerance is not None and cutoff is not None:
            raise ValueError("Choose either a fixed cutoff or an estimated tail tolerance.")
        tol = 1e-9 if tolerance is None else scalar(tolerance, "tolerance", positive=True)
        if not 1e-15 <= tol <= 1e-2:
            raise ValueError("Tail tolerance must be in [1e-15, 0.01].")
        self.alpha = 0.5 / scale
        self.compact = gravity.tree_options.kernel.name == "Spline"
        h = gravity.softening
        largest = float(np.max(h, initial=0.0)) if h is not None else 0.0
        if not self.compact and h is not None and np.any(h != largest):
            raise ValueError("Mesh splitting needs uniform Plummer lengths. Use Ewald or mixed spline supports.")
        self.h = 0.0 if self.compact else largest
        if cutoff is None:
            inner = np.sqrt(2 - np.log(tol)) / self.alpha
            self.cutoff = max(inner, largest if self.compact else 0.0) / 0.9
        else:
            self.cutoff = scalar(cutoff, "cutoff", positive=True)
        if self.cutoff < 5 * scale or self.cutoff > box / 2:
            raise ValueError("Require 5*split_scale <= cutoff <= box_size/2. Refine the mesh or adjust the split.")
        if self.compact and largest > 0.9 * self.cutoff:
            raise ValueError("Spline support must end before the short-range taper.")
        self.background = Background(gravity, box, self.alpha)
        self.tail = self.background.mass * tail_mean(box, self.alpha, self.cutoff, self.h)
        self.mesh = Mesh(gravity, box, threads, isolated=False, mesh=mesh, split_scale=scale, **options)
        self.mesh.self_phi, self.mesh.self_tidal = long_self(box, self.alpha, self.h)
        self.hierarchy = hierarchy
        self.patch = None
        weights = None
        if refinement is not None:
            from ._refinement import Patch

            self.patch = Patch(self, refinement)
            weights = self.patch.weights
        self.cells = None if hierarchy else _native.GravityCells(gravity.pos, box, self.cutoff, weights)
        self.diagnostics = {
            **self.mesh.diagnostics,
            "split_scale": scale,
            "cutoff": self.cutoff,
            "taper_start": 0.9 * self.cutoff,
            "tail_tolerance": tol if cutoff is None else None,
        }
        if self.cells is not None:
            self.diagnostics["cells_per_axis"] = self.cells.cells_per_axis
        if self.patch is not None:
            self.diagnostics.update(self.patch.diagnostics)

    def evaluate(
        self, targets: Targets, tidal: bool, diagnostics: dict[str, Any]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if targets.lengths is not None:
            limit = 0.9 * self.cutoff if self.compact else self.h
            if np.any(targets.lengths > limit):
                raise ValueError("target_softening exceeds the matched short-range support or common Plummer length.")
        g = self.gravity
        if self.patch is not None:
            self.patch.check_size(tidal)
        phi, acc, tensor = self.mesh.evaluate(targets, tidal, diagnostics)
        if self.hierarchy is not None:
            short = self.hierarchy.evaluate(
                targets, tidal, diagnostics, alpha=self.alpha, cutoff=self.cutoff, taper=True
            )
        else:
            assert self.cells is not None
            w = None
            if self.patch is not None:
                w = self.patch.add(targets, (phi, acc, tensor), tidal, diagnostics)
            short = neighbours(
                self.cells,
                g,
                targets,
                box=self.box,
                threads=self.threads,
                tidal=tidal,
                alpha=self.alpha,
                cutoff=self.cutoff,
                weights=w,
            )
        phi += short[0]
        phi += self.background(targets.lengths) - self.tail
        acc += short[1]
        if tidal:
            tensor += short[2]
        return phi, acc, tensor
