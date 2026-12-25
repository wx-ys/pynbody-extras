"""Shared geometry of the selected particles in the current frame."""

from typing import Any

import numpy as np
from pynbody import units
from pynbody.snapshot import SimSnap


def _physical(value: Any, target: str, **context: float) -> Any:
    if isinstance(value, str | units.UnitBase):
        return units.Unit(value).ratio(target, **context)
    if units.has_unit(value):
        return np.asarray(value, dtype=float) * value.units.ratio(target, **context)
    return value


def _box_length(box_size: Any) -> float:
    raw = np.asarray(box_size)
    if raw.shape or raw.dtype.kind not in "iuf" or not 0 < raw < np.inf:
        raise ValueError("box_size must be a finite positive length.")
    return float(raw)


def minimum_image(delta: np.ndarray, box_size: float | None) -> np.ndarray:
    """Wrap displacements into half a cubic box without modifying the input."""
    if box_size is None:
        return delta
    length = _box_length(box_size)
    return delta - length * np.rint(delta / length)


def coordinates(sim: SimSnap, box_size: Any) -> tuple[np.ndarray, float]:
    """Native coordinates for distance comparisons and a conversion to physical kpc."""
    pos = sim["pos"]
    scale = pos.units.ratio("kpc", **sim.conversion_context())
    xyz = np.asarray(pos, dtype=float)
    if xyz.shape != (len(sim), 3) or not np.isfinite(xyz).all():
        raise ValueError("Positions must be finite three-vectors.")
    if box_size is not None:
        length = _box_length(box_size)
        xyz = xyz % length
        # A tiny negative coordinate can round all the way up to the box edge.
        xyz[xyz == length] = 0
    return xyz, scale
