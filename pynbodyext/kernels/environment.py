"""Projected and spatial densities from positions or measured distances."""

from typing import Any

import numpy as np
from pynbody.array import SimArray
from scipy.spatial import cKDTree

from pynbodyext.kernels.neighbourhood import _physical
from pynbodyext.util._integers import check_integer

_AMBIENT = {
    "density": "g cm^-3",
    "temperature": "K",
    "gas_velocity": "km s^-1",
    "relative_velocity": "km s^-1",
    "relative_speed": "km s^-1",
    "ram_pressure": "dyn cm^-2",
}


def _positive(value: Any, name: str) -> float:
    if np.ndim(value) != 0 or np.asarray(value).dtype.kind not in "iuf" or not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a finite positive scalar.")
    return float(value)


def _validate_neighbours(k: int, projection: str | None) -> None:
    check_integer(k, "k")
    if projection not in (None, "x", "y", "z"):
        raise ValueError("projection must be x, y, z or None.")


def _density_from_positions(
    positions: Any, k: int, *, box_size: Any, mean_density: Any, projection: str | None
) -> dict[str, Any]:
    context = positions.conversion_context() if hasattr(positions, "conversion_context") else {}
    coords = np.asarray(_physical(positions, "kpc", **context), dtype=float)
    if coords.ndim != 2 or coords.shape[1] != 3 or not np.isfinite(coords).all():
        raise ValueError("positions must contain finite rows of three coordinates.")
    if projection is not None:
        coords = np.delete(coords, "xyz".index(projection), axis=1)
    n, dim = coords.shape
    if box_size is not None:
        box_size = _positive(_physical(box_size, "kpc", **context), "box_size")
        coords = coords % box_size
        coords[coords >= box_size] = 0
        if mean_density is None and n:
            mean_density = n / box_size**dim
    distance = np.full(n, np.nan)
    if n > k:
        # Request only the final order statistic, even for large k.
        distance = cKDTree(coords, boxsize=box_size).query(coords, k=[int(k) + 1])[0][:, 0]
    return _density_from_distance(distance, k, dim, mean_density, context)


def _density_from_distance(
    distance: np.ndarray, k: int, dim: int, mean_density: Any, context: dict[str, Any]
) -> dict[str, Any]:
    target = f"kpc^-{dim}"
    mean = np.nan if mean_density is None else _positive(_physical(mean_density, target, **context), "mean_density")
    volume = (4 * np.pi / 3 if dim == 3 else np.pi) * distance**dim
    density = np.divide(k, volume, out=np.full_like(distance, np.nan), where=volume > 0)
    return {
        "distance": SimArray(distance, "kpc"),
        "number_density": SimArray(density, target),
        "overdensity": SimArray(density / mean - 1, "1"),
        "mean_density": SimArray(mean, target),
    }
