"""Select reproducible spatially stratified previews by original particle row."""

from __future__ import annotations

from typing import Any

import numpy as np
from pynbody import units

from pynbodyext.util.arrays import lengths_in_kpc, scalar_in_units

__all__ = ["SpatialIndex"]


def _integer(value: Any, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer of at least {minimum}.")
    return int(value)


def _fraction(fraction: float) -> float:
    raw = np.asarray(fraction)
    if raw.shape or raw.dtype.kind not in "iuf" or np.ma.is_masked(fraction) or units.has_unit(fraction):
        raise ValueError("Supply a numeric preview fraction in [0, 1].")
    if not 0 <= raw <= 1:
        raise ValueError("Supply a preview fraction in [0, 1].")
    return float(raw)


def _cells(xyz: np.ndarray, box: np.ndarray | None, cells: int) -> np.ndarray:
    """Flatten only occupied particle coordinates, including constant axes."""
    if cells**3 > 2**63:
        raise ValueError("The cell indices must fit in a signed 64-bit integer.")
    if not len(xyz):
        return np.empty(0, dtype=np.int64)
    if box is None:
        with np.errstate(over="ignore"):
            side = np.ptp(xyz, axis=0)
        if not np.isfinite(side).all():
            raise ValueError("Recenter or rescale the particle positions.")
        relative = (xyz - xyz.min(axis=0)) / np.where(side > 0, side, 1)
    else:
        relative = xyz / box
    i, j, k = np.minimum(relative * cells, cells - 1).astype(np.int64).T
    return (i * cells + j) * cells + k


def _interleave(groups: np.ndarray, phase: np.ndarray) -> np.ndarray:
    """Merge locally shuffled rows by fractional progress, staggering sparse cells."""
    start = np.r_[0, 1 + np.flatnonzero(groups[1:] != groups[:-1])]
    count = np.diff(np.r_[start, len(groups)])
    rank = np.arange(len(groups)) - np.repeat(start, count)
    score = (rank + phase[groups]) / np.repeat(count, count)
    return np.argsort(score, kind="stable")


class SpatialIndex:
    """Index a detached particle selection for nested preview samples.

    Parameters
    ----------
    positions : array_like
        Finite xyz positions, shape (N, 3), in physical kpc.
    cells : int, default 16
        Positive number of grid divisions per axis for stratification.
    seed : int, default 42
        Seed for reproducible local permutations.
    boxsize : quantity, optional
        Constant periodic box length or xyz periods in kpc. Omit for open
        geometry.
    support : array_like, default 0.0
        One nonnegative length or one radius per row in kpc.

    Returns
    -------
    SpatialIndex
        Reusable sample order and spatial selection index into the original rows.

    See Also
    --------
    particle_preview : Accumulate sampled rows on an orthographic camera.

    Notes
    -----
    Supply finite (N, 3) positions, an optional scalar or xyz periodic boxsize
    and a nonnegative support radius per particle (or one common radius).
    For a compact SPH kernel of radius 2h use ``support=2 * gas["smooth"]``.
    Bare lengths are kpc. Duplicate positions keep their distinct source rows.
    The index owns its geometry. Rebuild it if the selection or geometry changes.

    The local permutation in each occupied cell comes from a private seeded
    generator. Rows from different cells are interleaved in proportion to
    occupancy. A partial preview can miss rare structures. Use the full source
    selection for physical measurements.

    Examples
    --------
    Index two particles separated by 3 kpc.

    >>> from pynbodyext import viz
    >>> idx = viz.SpatialIndex([[0, 0, 0], [3, 0, 0]])
    >>> assert idx.sphere([0, 0, 0], 1).tolist() == [0] and idx.sample(1).size == 2
    """

    def __init__(
        self, positions: Any, *, cells: int = 16, seed: int = 42, boxsize: Any = None, support: Any = 0.0
    ) -> None:
        cells = _integer(cells, "cells", 1)
        rng = np.random.default_rng(_integer(seed, "seed", 0))
        xyz = lengths_in_kpc(positions).copy()
        if xyz.ndim != 2 or xyz.shape[1] != 3:
            raise ValueError("Supply an (N, 3) array of particle positions.")
        context = positions.conversion_context() if hasattr(positions, "conversion_context") else {}

        def lengths(value: Any, name: str) -> np.ndarray:
            if isinstance(value, str) or units.is_unit(value):
                value = scalar_in_units(value, "kpc", name, **context)
            return lengths_in_kpc(value)

        self._box: np.ndarray | None = None
        if boxsize is not None:
            box = lengths(boxsize, "boxsize")
            if box.shape not in ((), (3,)) or np.any(box <= 0):
                raise ValueError("Supply a positive box length or xyz triple.")
            self._box = np.broadcast_to(box, (3,)).copy()
            xyz %= self._box
            xyz[xyz == self._box] = 0
        reach = lengths(support, "support")
        if reach.shape not in ((), (len(xyz),)) or np.any(reach < 0):
            raise ValueError("Supply one nonnegative support radius or one per particle.")
        self._xyz = xyz
        self._reach = np.broadcast_to(reach.copy(), (len(xyz),))
        # Sorting shuffled rows leaves a random order inside each occupied cell.
        codes = _cells(xyz, self._box, cells)
        shuffled = rng.permutation(len(xyz))
        self._rows = shuffled[np.argsort(codes[shuffled], kind="stable")]
        codes = codes[self._rows]
        self._start = np.flatnonzero(np.r_[True, codes[1:] != codes[:-1]]) if len(codes) else np.empty(0, dtype=np.intp)
        self._counts = np.diff(np.r_[self._start, len(codes)])
        self._phase = rng.random(len(self._start))
        grouped = xyz[self._rows]
        self._low = np.minimum.reduceat(grouped, self._start)
        self._high = np.maximum.reduceat(grouped, self._start)
        self._support = np.maximum.reduceat(self._reach[self._rows], self._start)
        self._order: np.ndarray | None = None

    def sample(self, fraction: float) -> np.ndarray:
        """Return the first ceil(fraction * N) original row indices in preview order."""
        stop = int(np.ceil(_fraction(fraction) * len(self._rows)))
        if not stop:
            return np.empty(0, dtype=np.intp)
        if self._order is None:
            groups = np.repeat(np.arange(len(self._counts)), self._counts)
            self._order = self._rows[_interleave(groups, self._phase)]
        return self._order[:stop].copy()

    def _separation(self, positions: np.ndarray, center: np.ndarray) -> np.ndarray:
        delta = np.abs(positions - center)
        if self._box is not None:
            np.minimum(delta, self._box - delta, out=delta)
        return delta

    def sphere(self, center: Any, radius: Any, *, fraction: float = 1.0) -> np.ndarray:
        """Select each source row whose support intersects the closed query ball.

        Periodic distances use the nearest image. The sample fraction applies
        to the intersecting particles after the exact distance test.
        """
        fraction = _fraction(fraction)
        point = lengths_in_kpc(center)
        distance = scalar_in_units(radius, "kpc", "radius")
        if point.shape != (3,) or distance < 0:
            raise ValueError("Supply an xyz center and a nonnegative radius.")
        if self._box is not None:
            point = point % self._box
        # Per-axis distances to occupied bounding intervals give a conservative
        # shortlist even when a support sphere crosses the periodic boundary.
        gap = np.minimum(self._separation(self._low, point), self._separation(self._high, point))
        gap[(self._low <= point) & (point <= self._high)] = 0
        keep = np.flatnonzero(np.hypot.reduce(gap, axis=1) <= distance + self._support)
        if not len(keep) or not fraction:
            return np.empty(0, dtype=np.intp)
        counts = self._counts[keep]
        offset = self._start[keep] - (np.cumsum(counts) - counts)
        candidates = self._rows[np.arange(counts.sum()) + np.repeat(offset, counts)]
        delta = self._separation(self._xyz[candidates], point)
        inside = np.hypot.reduce(delta, axis=1) <= distance + self._reach[candidates]
        rows = candidates[inside]
        if len(rows) == 0:
            return rows
        groups = np.repeat(keep, counts)[inside]
        order = _interleave(groups, self._phase)
        return rows[order[: int(np.ceil(fraction * len(rows)))]]
