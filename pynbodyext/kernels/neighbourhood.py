"""Shared geometry of the selected particles in the current frame."""

from typing import Any

import numpy as np
from pynbody import units

from pynbodyext.util.arrays import box_length


def _physical(value: Any, target: str, **context: float) -> Any:
    if isinstance(value, str | units.UnitBase):
        return units.Unit(value).ratio(target, **context)
    if units.has_unit(value):
        return np.asarray(value, dtype=float) * value.units.ratio(target, **context)
    return value


def minimum_image(delta: np.ndarray, box_size: float | np.ndarray | None) -> np.ndarray:
    """Wrap Cartesian displacements in the same units as the supplied sides.

    Use a scalar for a cube or one side per component on the last axis.
    Half-period ties round the image number to even. Callers that require
    a unique direction must exclude ties. Isolated displacements are
    returned unchanged. Never modify the input.
    """
    if box_size is None:
        return delta
    length: float | np.ndarray
    if np.ndim(box_size) == 0:
        length = box_length(box_size)
    else:
        length = np.asarray(box_size)
        if (
            length.shape != delta.shape[-1:]
            or length.dtype.kind not in "iuf"
            or np.ma.is_masked(box_size)
            or not np.all((length > 0) & np.isfinite(length))
        ):
            raise ValueError("box_size must have one finite positive length per coordinate.")
    return delta - length * np.rint(delta / length)
