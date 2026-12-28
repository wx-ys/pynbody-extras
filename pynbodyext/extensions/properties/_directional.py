"""Direction-resolved CGM profiles and angular votes for candidate boundaries."""

import numpy as np
from pynbody.snapshot import SimSnap

from pynbodyext.calculate.bins.axes import BinAxis
from pynbodyext.kernels.vectors import nearest_direction
from pynbodyext.util._particle_fields import shell_radii


def _cell_groups(sim: SimSnap, axis: BinAxis, axes: np.ndarray, scale: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Assign a common particle selection to angular cells and half-open shells."""
    radius = shell_radii(sim)
    if scale != 1:
        radius = radius * scale
    shells, inside = axis.assign(radius)
    inside &= radius > 0
    cell = nearest_direction(np.asarray(sim["pos"])[inside].astype(float, copy=False), axes)
    return inside, shells[inside] * len(axes) + cell
