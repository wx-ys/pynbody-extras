"""Validate and detach scalar arrays for images and Cartesian grids."""

from collections.abc import Mapping
from typing import Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.util.arrays import physical_unit
from pynbodyext.util.rays import _geometry

from ._volume_ops import _volume_kernel


def unwrapped(value: Any) -> Any:
    """Recover the SimArray and its conversion context inside a MaskedArray."""
    return value.data if np.ma.isMaskedArray(value) and not units.has_unit(value) else value


def _native_array(data: np.ndarray, mask: np.ndarray | None, scale: float) -> np.ndarray | None:
    kernel = _volume_kernel("viz_array")
    return None if kernel is None else kernel(data, mask, scale)


def detached_values(data: np.ndarray, mask: np.ndarray | None, scale: float) -> np.ndarray:
    """Scale into owned storage and apply a mask without writing through a view."""
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Expected a finite positive unit conversion.")
    if mask is None and scale == 1:
        return data.copy(order="C")
    result = _native_array(data, mask, scale)
    if result is None:
        result = np.multiply(data, scale, dtype=float, order="C")
        if mask is not None:
            result[mask] = np.nan
    return result


def column(value: Any, unit: Any, mask: Any, shape: tuple[int, ...], *, physical: bool) -> tuple[np.ndarray, Any]:
    """Detach a column, retaining an image label or resolving physical volume units."""
    data = np.asarray(value)
    if data.shape != shape or data.dtype.kind not in "iuf" or data.size == 0:
        raise ValueError(f"Expected a nonempty real scalar array of shape {shape}.")
    if mask is not None:
        if np.ma.is_masked(mask):
            raise ValueError("A mask cannot itself have missing samples.")
        mask = np.asarray(mask)
        if mask.shape != shape or mask.dtype.kind != "b":
            raise ValueError("Supply a Boolean mask with the same shape as the data.")
    if np.ma.isMaskedArray(value) and value.mask is not np.ma.nomask:
        hidden = np.ma.getmaskarray(value)
        mask = hidden if mask is None else hidden | mask

    raw = unwrapped(value)
    scale = 1.0
    if units.has_unit(raw) or physical:
        target = units.Unit(unit) if isinstance(unit, str) else unit
        if target is None:
            target = raw.units if units.has_unit(raw) else units.Unit("1")
        if not units.is_unit(target):
            raise ValueError("Supply a pynbody unit or a unit string.")
        source = raw.units if units.has_unit(raw) else target
        unit = physical_unit(target) if physical else target
        context = raw.conversion_context() if hasattr(raw, "conversion_context") else {}
        scale = source.ratio(unit, **context)
    return detached_values(data, mask, scale), unit


def cartesian_arrays(
    values: Any, axes: Any, edges: Any, flags: Any, periodic: bool, unit: Any, mask: Any
) -> dict[str, Any]:
    """Normalize geometry once and check every scalar field against its physical edges."""
    if np.ma.is_masked(flags) or np.ma.is_masked(axes):
        raise ValueError("Grid geometry cannot be masked.")
    edges = tuple(edges)
    if any(np.ma.is_masked(e) for e in edges):
        raise ValueError("Grid edges cannot be masked.")
    spec = {"axes": axes, "edges": tuple(unwrapped(e) for e in edges), "include_rightmost": flags, "periodic": periodic}
    names, bounds, right, repeat = _geometry(spec)
    fields = values if isinstance(values, Mapping) else {"values": values}
    if not fields or any(not isinstance(k, str) or not k.isidentifier() or k in spec for k in fields):
        raise ValueError("Supply field identifiers distinct from grid geometry.")
    for option in (unit, mask):
        if isinstance(option, Mapping) and not option.keys() <= fields.keys():
            raise ValueError("Unit and mask keys must refer to supplied fields.")
    result: dict[str, Any] = {
        "axes": names,
        "edges": tuple(SimArray(edge.copy(), "kpc", copy=False) for edge in bounds),
        "include_rightmost": tuple(bool(r) for r in right),
        "periodic": bool(repeat),
    }
    shape = tuple(len(edge) - 1 for edge in bounds)
    for name, field in fields.items():
        target = unit.get(name) if isinstance(unit, Mapping) else unit
        hidden = mask.get(name) if isinstance(mask, Mapping) else mask
        array, label = column(field, target, hidden, shape, physical=True)
        result[name] = SimArray(array, label, copy=False)
    return result
