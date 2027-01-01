"""Shared geometry of the selected particles in the current frame."""

from typing import Any

import numpy as np
from pynbody import units

from pynbodyext.util.arrays import box_length, quantity_values, required_array


def _physical(value: Any, target: str, **context: float) -> Any:
    if isinstance(value, str | units.UnitBase):
        return units.Unit(value).ratio(target, **context)
    value = required_array(value, "Physical input")
    if np.asarray(value).dtype.kind not in "iuf":
        raise ValueError(f"Expected real values in {target}.")
    if units.has_unit(value):
        return quantity_values(value, target, **context)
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


def in_compact_chart(levers: np.ndarray, box_size: float) -> bool:
    """Check that a set of physical levers spans less than half a period along every axis."""
    length = box_length(box_size)
    return not len(levers) or bool(np.all(np.ptp(levers, axis=0) < length / 2))


def periodic_offset(points: np.ndarray, origin: np.ndarray, box_size: float) -> np.ndarray:
    """Form precise minimum-image displacements between two sets of coordinates.

    For a cubic box this is minimum_image(points - origin, box_size)
    with the low bits of the subtraction retained at seams and ties.
    Inputs are real positions in the same chart. Broadcasting applies.
    """
    length = box_length(box_size)

    def reduced(values: np.ndarray) -> np.ndarray:
        # Reducing by an even number of periods preserves half-box ties.
        # The final image shift is then 0, ±L or ±2L, all exact.
        if np.ma.is_masked(values) or np.asarray(values).dtype.kind not in "iuf":
            raise ValueError("Expected unmasked real positions.")
        x = np.asarray(values, dtype=float)
        lo, hi = x.min(initial=0.0), x.max(initial=0.0)
        if not np.isfinite(lo) or not np.isfinite(hi):
            raise ValueError("Expected finite positions.")
        if lo >= -length and hi <= length:
            return x
        x = np.fmod(x, 2 * length)
        return np.where(np.abs(x) > length, x - np.copysign(2 * length, x), x)

    a, b = reduced(points), reduced(origin)
    high = a - b
    v = a - high
    low = (a - (high + v)) + (v - b)
    main = minimum_image(high, length)
    result = np.asarray(main + low)
    # Distinguish an exact tie from a value rounded onto it. Either
    # side of this surface selects a different nearest image.
    half = length / 2
    boundary = np.abs(result) >= half
    if boundary.any():
        r = result[boundary]
        remainder = (main[boundary] - r) + low[boundary]
        change = (np.abs(r) > half) | (np.sign(r) * remainder > 0)
        result[boundary] = np.where(change, r - np.copysign(length, r), r)
    return result
