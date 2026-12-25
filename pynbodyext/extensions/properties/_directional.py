"""Direction-resolved CGM profiles and angular votes for candidate boundaries."""

import numpy as np

from pynbodyext.calculate.bins.axes import BinAxis


def _nearest(xyz: np.ndarray, axes: np.ndarray) -> np.ndarray:
    """Bound temporary dot-product storage and prefer the first direction at ties."""
    nearest = np.empty(len(xyz), dtype=np.intp)
    block = max(1, 1_000_000 // len(axes))
    for start in range(0, len(xyz), block):
        part = slice(start, start + block)
        nearest[part] = np.argmax(xyz[part] @ axes.T, axis=1)
    return nearest


def _cell_groups(xyz: np.ndarray, axis: BinAxis, axes: np.ndarray, scale: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Assign a common particle selection to angular cells and half-open shells."""
    if not np.isfinite(xyz).all():
        raise ValueError("Positions must be finite.")
    radius = np.hypot.reduce(xyz, axis=1) * scale
    shells, inside = axis.assign(radius)
    inside &= radius > 0
    cell = _nearest(xyz[inside], axes)
    return inside, shells[inside] * len(axes) + cell
