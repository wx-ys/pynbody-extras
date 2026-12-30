"""Signed periodic representatives for tree walks and Fourier phases."""

from __future__ import annotations

import numpy as np


def fundamental(points: np.ndarray, box: float, upper: float | None = None) -> np.ndarray:
    """Keep source coordinates in one period and avoid lossy probe shifts.

    For a positive source tree an external probe can lie to the left
    of the chart. Keep its signed remainder if adding L would round it.
    Values at or below -L/2 can always be shifted exactly.
    """
    if not box or not points.size:
        return points
    if upper is None:
        upper = box / 2
    lower = upper - box
    if float(points.min()) > lower and float(points.max()) <= upper:
        return points
    reduced = np.fmod(points, box, dtype=float)
    below = reduced <= lower
    above = reduced > upper
    left = reduced[below]
    shifted = left + box
    reduced[below] = np.where(shifted - box == left, shifted, left)
    reduced[above] -= box
    return reduced


def relative_phase(point: np.ndarray, sources: np.ndarray, box: float) -> np.ndarray:
    """Accurate displacement from centred sources to one centred point.

    All coordinates lie within half a box of zero. A shift of at most
    one period suffices. Retain the low bits of the first subtraction
    for close pairs across the boundary, as in the native particle sum.
    """
    delta = np.subtract(point, sources, dtype=float)
    v = point - delta
    tail = (point - (delta + v)) + (v - sources)
    delta -= box * np.rint(delta / box)
    delta += tail
    return delta
