"""Shared source hierarchy for isolated and periodic walks."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from pynbodyext import _native

if TYPE_CHECKING:
    from ._solver import Targets
    from .base import Gravity


def _fundamental(points: np.ndarray, box: float) -> np.ndarray:
    """Avoid copying a complete snapshot that is already in the chart."""
    if not box or (not points.size or (float(points.min()) >= 0 and float(points.max()) < box)):
        return points
    return np.remainder(points, box, dtype=float)


class Hierarchy:
    """One immutable tree per source chart, with counters local to each query."""

    def __init__(
        self,
        gravity: Gravity,
        box: float,
        threads: int,
        theta: float,
        capacity: int,
        order: int,
        *,
        dual: bool,
        rtol: float,
        atol: float,
    ):
        if order < 2:
            raise ValueError("FMM and screened walks require multipole_order in [2, 5].")
        self.dual = dual
        self.rtol = rtol
        self.atol = atol
        self.box = box
        self.threads = threads
        self.theta = min(theta, 1.0)
        points = _fundamental(gravity.pos, box)
        self.tree = gravity._source_tree(points, capacity, order) if len(points) else None
        self.diagnostics: dict[str, Any] = {"theta": self.theta, "multipole_order": order, "leaf_capacity": capacity}

        if dual:
            self.diagnostics.update(rtol=rtol, atol=atol, acceptance="local_force" if rtol or atol else "geometric")

    def evaluate(
        self,
        targets: Targets,
        tidal: bool,
        diagnostics: dict[str, Any],
        *,
        alpha: float = 0.0,
        cutoff: float = 0.0,
        taper: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        fields, far, pairs, shifts, evaluated = _native.walk_field(
            self.tree,
            _fundamental(targets.points, self.box),
            targets.rows,
            targets.lengths,
            self.threads,
            tidal,
            self.theta,
            self.box,
            alpha,
            cutoff,
            taper,
            self.dual,
            targets.internal,
            self.rtol,
            self.atol,
        )
        if self.dual:
            diagnostics["m2l"] = diagnostics.get("m2l", 0) + far
            diagnostics["l2l"] = diagnostics.get("l2l", 0) + shifts
            diagnostics["l2p"] = diagnostics.get("l2p", 0) + evaluated
            diagnostics["symmetric_walk"] = targets.internal
        else:
            diagnostics["m2p"] = diagnostics.get("m2p", 0) + far
        diagnostics["p2p"] = diagnostics.get("p2p", 0) + pairs
        return fields
