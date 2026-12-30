"""Shared source hierarchy for isolated and periodic walks."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from pynbodyext import _native

if TYPE_CHECKING:
    from ._contract import Targets
    from .base import Gravity


def _fundamental(points: np.ndarray, box: float, upper: float) -> np.ndarray:
    """Use the same open-left chart for sources and targets.

    A negative coordinate very close to zero rounds to L when reduced
    to [0, L). Keep zero strictly inside the chart, so that a distinct
    external neighbour cannot be mistaken for a singular coincidence.
    """
    if not box or not points.size:
        return points
    lower = upper - box
    if float(points.min()) > lower and float(points.max()) <= upper:
        return points
    reduced = np.fmod(points, box, dtype=float)
    below = reduced <= lower
    above = reduced > upper
    reduced[below] += box
    reduced[above] -= box
    return reduced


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
        target_capacity: int,
        rtol: float,
        atol: float,
        bounded: bool,
    ):
        if bounded and not (rtol or atol):
            raise ValueError("Bounded acceptance requires a positive rtol or atol.")
        self.bounded = bounded
        self.dual = dual
        self.target_capacity = target_capacity
        self.rtol = rtol
        self.atol = atol
        self.box = box
        self.threads = threads
        self.theta = min(theta, 1.0)
        # Move the right endpoint just far enough to reuse a cached
        # positive-chart source tree. Otherwise use a centred chart.
        self.upper = box / 2
        if box and len(gravity.pos):
            lo, hi = float(gravity.pos.min()), float(gravity.pos.max())
            if lo >= 0.0 and hi < box:
                self.upper = max(self.upper, hi)
        points = _fundamental(gravity.pos, box, self.upper)
        self.tree = gravity._source_tree(points, capacity, order) if len(points) else None
        self.diagnostics: dict[str, Any] = {"theta": self.theta, "multipole_order": order, "leaf_capacity": capacity}

        if dual:
            self.diagnostics.update(
                target_leaf_capacity=target_capacity,
                rtol=rtol,
                atol=atol,
                acceptance="bounded" if bounded else "local_force" if rtol or atol else "geometric",
            )

    def isolated(self, targets: Targets, names: tuple[str, ...], diagnostics: dict[str, Any]) -> dict[str, np.ndarray]:
        """Use one legacy walk for force and potential, plus independent analytic tides."""
        assert self.tree is not None
        result = {}
        if "tidal" in names:
            # The Cartesian walk opens across changes in pair softening
            # and supplies derivatives through degree p-2.
            result["tidal"] = self.evaluate(targets, True, diagnostics)[2]
        pair = [name for name in names if name != "tidal"]
        if len(pair) == 2:
            if targets.internal:
                fields = self.tree.field(None, self.theta, self.threads)
            else:
                fields = self.tree.field(targets.points, self.theta, self.threads, targets.rows, targets.lengths)
            result["potential"], result["acceleration"], _ = fields
        elif pair:
            name = pair[0]
            if targets.internal:
                result[name] = getattr(self.tree, "compute_" + name + "s")(self.theta, self.threads)
            else:
                result[name] = getattr(self.tree, name + "s_at_points")(
                    targets.points, self.theta, self.threads, targets.rows, targets.lengths
                )
        return result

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
        fields, far, pairs, shifts, evaluated, bound, refined = _native.walk_field(
            self.tree,
            _fundamental(targets.points, self.box, self.upper),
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
            self.bounded,
            self.target_capacity,
        )
        if self.dual:
            diagnostics["m2l"] = diagnostics.get("m2l", 0) + far
            diagnostics["l2l"] = diagnostics.get("l2l", 0) + shifts
            diagnostics["l2p"] = diagnostics.get("l2p", 0) + evaluated
            diagnostics["symmetric_walk"] = targets.internal
            if targets.internal:
                diagnostics["target_leaf_capacity"] = self.diagnostics["leaf_capacity"]
            if self.bounded:
                diagnostics["max_acceleration_bound"] = max(bound, diagnostics.get("max_acceleration_bound", 0.0))
                diagnostics["refinements"] = int(refined) + diagnostics.get("refinements", 0)
        else:
            diagnostics["m2p"] = diagnostics.get("m2p", 0) + far
        diagnostics["p2p"] = diagnostics.get("p2p", 0) + pairs
        return fields
