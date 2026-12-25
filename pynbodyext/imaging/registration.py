"""Check image registration and convert physical units across simulation epochs."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from pynbody import units

from pynbodyext.util.arrays import physical_unit, scaled_values

if TYPE_CHECKING:
    from .image import ImageData, RGBImage


def factor(
    source: Any, target: Any, context: dict[str, float], target_context: dict[str, float] | None = None
) -> float:
    """Convert known quantities or leave two unlabeled axes in the same native frame."""
    if isinstance(source, units.NoUnit):
        source = None
    if isinstance(target, units.NoUnit):
        target = None
    if source is None and target is None:
        return 1.0
    if source is None or target is None:
        raise ValueError("Cannot combine missing and explicit units.")
    try:
        if target_context is not None and target_context != context:
            # A direct ratio cancels a and h even when they refer to different snapshots.
            reference = physical_unit(units.Unit(target))
            scale = float(units.Unit(source).ratio(reference, **context))
            scale /= float(units.Unit(target).ratio(reference, **target_context))
        else:
            scale = float(units.Unit(source).ratio(target, **context))
    except (units.UnitsException, ValueError, KeyError, ArithmeticError) as exc:
        raise ValueError(f"Incompatible units: {source} and {target}.") from exc
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Unit conversion must have a finite positive scale.")
    return scale


def fixed_unit(unit: Any, context: dict[str, float]) -> Any:
    """Bind a display unit to its epoch without changing another map's detector context."""
    if unit is None or isinstance(unit, units.NoUnit):
        return unit
    original = units.Unit(unit)
    physical = physical_unit(original)
    if physical == original:
        return unit
    return original.ratio(physical, **context) * physical


def converted_pixels(image: ImageData, unit: Any, context: dict[str, float]) -> np.ndarray:
    """Express an image in the reference epoch's units without changing the original."""
    return scaled_values(image.data, factor(image.units, unit, image.conversion_context, context))


def check_edges(
    image: ImageData | RGBImage,
    edges: tuple[Any, Any],
    axis_units: tuple[Any, Any],
    target_context: dict[str, float] | None = None,
) -> None:
    """Require the same pixel edges after converting each axis in its own frame."""
    for current, src, expected, target in zip(
        (image.x_edges, image.y_edges), (image.x_units, image.y_units), edges, axis_units, strict=True
    ):
        if (current is None) != (expected is None):
            raise ValueError("Image and target grid must both specify pixel edges.")
        scale = factor(src, target, image.conversion_context, target_context)
        if current is not None and (
            current.shape != np.shape(expected)
            or not np.allclose(current * scale, np.asarray(expected), rtol=1e-12, atol=0)
        ):
            raise ValueError("Image pixel edges do not match the target grid.")
