"""Shared source hierarchy for periodic real-space evaluations."""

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

    def __init__(self, gravity: Gravity, box: float, threads: int, theta: float, capacity: int, order: int):
        if order < 2:
            raise ValueError("Screened tree walks require multipole_order in [2, 5].")
        self.box = box
        self.threads = threads
        self.theta = min(theta, 1.0)
        points = _fundamental(gravity.pos, box)
        self.tree = gravity._source_tree(points, capacity, order)
        self.diagnostics: dict[str, Any] = {"theta": self.theta, "multipole_order": order, "leaf_capacity": capacity}

    def evaluate(
        self, targets: Targets, tidal: bool, diagnostics: dict[str, Any], *, alpha: float, cutoff: float, taper: bool
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        fields, far, pairs, _, _ = _native.walk_field(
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
        )
        diagnostics["m2p"] = diagnostics.get("m2p", 0) + far
        diagnostics["p2p"] = diagnostics.get("p2p", 0) + pairs
        return fields
