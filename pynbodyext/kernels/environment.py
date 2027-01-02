"""Projected and spatial densities from positions or measured distances."""

from typing import Any

import numpy as np
from pynbody.array import SimArray
from scipy.spatial import cKDTree

from pynbodyext.kernels.neighbourhood import _physical, periodic_offset
from pynbodyext.util._integers import check_integer
from pynbodyext.util.arrays import array_unit_source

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


class PeriodicSearch:
    """Index coordinates with a periodic tree and remeasure in the input chart.

    Parameters
    ----------
    points : ndarray
        Original coordinates with one, two or three columns.
    reference : ndarray
        Indices of the eligible reference rows.
    length : float
        Period of each axis in the coordinate units.

    Notes
    -----
    The tree uses binary scaling to avoid overflow and underflow in
    squared distances. Its padding covers wrapping two endpoints, periodic
    subtraction and a three-component norm. Only candidate retrieval uses
    the padding. Membership and rank distances use the original coordinates.

    Examples
    --------
    >>> import numpy as np
    >>> from pynbodyext.kernels.environment import PeriodicSearch
    >>> search = PeriodicSearch(np.array([[0.0], [-0.2]]), np.array([1]), 100.0)
    >>> assert search.within(0, 0.2).tolist() == [1]
    """

    def __init__(self, points: np.ndarray, reference: np.ndarray, length: float):
        self.points = points
        self.reference = reference
        self.length = length
        self.scale = np.ldexp(1.0, np.frexp(length)[1] - 1)
        box = length / self.scale
        self.padding = 8 * np.spacing(box)
        # A negative coordinate can round to L after wrapping. Unselected
        # rows may be missing and never enter the index or a query.
        with np.errstate(invalid="ignore"):
            self.wrapped = ((points % length) % length) / self.scale
        self.tree = cKDTree(self.wrapped[reference], boxsize=box)

    def distances(self, row: int | np.ndarray, candidates: np.ndarray) -> np.ndarray:
        """Return physical separations in the original coordinate units."""
        delta = periodic_offset(self.points[candidates], self.points[row], self.length)
        return np.hypot.reduce(delta, axis=-1)

    def within(self, row: int, radius: float) -> np.ndarray:
        """Return all reference indices within an inclusive physical aperture."""
        limit = min(radius, self.length) / self.scale + self.padding
        local = self.tree.query_ball_point(self.wrapped[row], limit)
        found = self.reference[local]
        return found[self.distances(row, found) <= radius]

    def counts(self, rows: np.ndarray, radius: float) -> np.ndarray:
        """Refine only counts with a possible boundary member, without a full pair list."""
        points = self.wrapped[rows]
        limit = radius / self.scale
        outer = self.tree.query_ball_point(points, limit + self.padding, return_length=True)
        inner = self.tree.query_ball_point(points, max(0.0, limit - self.padding), return_length=True)
        for i in np.flatnonzero((outer != inner) | (limit < self.padding)):
            inner[i] = len(self.within(rows[i], radius))
        return inner

    def self_rank(self, k: int) -> np.ndarray:
        """Find rank k for the full catalogue, excluding the query row itself."""
        # Fetch adjacent ranks in bulk. Remeasure a candidate list only
        # when wrapping may have reordered the requested rank.
        distances, local = self.tree.query(self.wrapped, k=[k, k + 1, k + 2])
        result = self.distances(np.arange(len(self.points)), self.reference[local[:, 1]])
        ambiguous = np.min(np.diff(distances, axis=1), axis=1) <= 2 * self.padding
        for row in np.flatnonzero(ambiguous):
            limit = distances[row, 1] + 2 * self.padding
            candidates = self.reference[self.tree.query_ball_point(self.wrapped[row], limit)]
            exact = self.distances(row, candidates[candidates != row])
            result[row] = np.partition(exact, k - 1)[k - 1]
        return result


def _density_from_positions(
    positions: Any, k: int, *, box_size: Any, mean_density: Any, projection: str | None
) -> dict[str, Any]:
    owner = array_unit_source(positions)
    context = owner.conversion_context() if hasattr(owner, "conversion_context") else {}
    coords = np.asarray(_physical(positions, "kpc", **context), dtype=float)
    if coords.ndim != 2 or coords.shape[1] != 3 or not np.isfinite(coords).all():
        raise ValueError("positions must contain finite rows of three coordinates.")
    if projection is not None:
        coords = np.delete(coords, "xyz".index(projection), axis=1)
    n, dim = coords.shape
    if box_size is not None:
        box_size = _positive(_physical(box_size, "kpc", **context), "box_size")
        if mean_density is None and n:
            mean_density = n / box_size**dim
    distance = np.full(n, np.nan)
    if n > k:
        if box_size is None:
            distance = cKDTree(coords).query(coords, k=[int(k) + 1])[0][:, 0]
        else:
            distance = PeriodicSearch(coords, np.arange(n), box_size).self_rank(int(k))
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
