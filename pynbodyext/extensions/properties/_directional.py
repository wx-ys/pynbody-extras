"""Direction-resolved CGM profiles and angular votes for candidate boundaries."""

import numpy as np

from pynbodyext.calculate.bins.axes import BinAxis
from pynbodyext.kernels.vectors import nearest_direction


def _cell_groups(xyz: np.ndarray, axis: BinAxis, axes: np.ndarray, scale: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Assign a common particle selection to angular cells and half-open shells."""
    if not np.isfinite(xyz).all():
        raise ValueError("Positions must be finite.")
    radius = np.hypot.reduce(xyz, axis=1) * scale
    shells, inside = axis.assign(radius)
    inside &= radius > 0
    cell = nearest_direction(xyz[inside], axes)
    return inside, shells[inside] * len(axes) + cell
