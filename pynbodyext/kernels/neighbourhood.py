"""Shared geometry of the selected particles in the current frame."""

from typing import Any

import numpy as np
from pynbody import units

from pynbodyext.util.arrays import _box_length


def _physical(value: Any, target: str, **context: float) -> Any:
    if isinstance(value, str | units.UnitBase):
        return units.Unit(value).ratio(target, **context)
    if units.has_unit(value):
        return np.asarray(value, dtype=float) * value.units.ratio(target, **context)
    return value


def minimum_image(delta: np.ndarray, box_size: float | None) -> np.ndarray:
    """Wrap displacements into half a cubic box without modifying the input."""
    if box_size is None:
        return delta
    length = _box_length(box_size)
    return delta - length * np.rint(delta / length)
