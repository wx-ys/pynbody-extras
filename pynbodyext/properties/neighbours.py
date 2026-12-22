"""Three-dimensional and projected halo environments in a periodic simulation cube."""

from collections.abc import Callable, Hashable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from pynbody import units
from pynbody.array import SimArray
from scipy.spatial import cKDTree

from pynbodyext.util._integers import as_integer

from .events import _number
from .matching import _column_number, _identities, _real_column, _rows

__all__ = ["NeighbourEnvironment", "neighbour_environment"]


@dataclass(frozen=True, slots=True)
class NeighbourEnvironment:
    """One row per target with distances in the units of the input positions."""

    targets: tuple[Hashable, ...]
    available: np.ndarray
    count: np.ndarray
    distances: dict[int, np.ndarray]
    nearest_more_massive: tuple[Hashable | None, ...]
    nearest_distance: np.ndarray
    max_mass_ratio: np.ndarray
    isolated: np.ndarray


def _check_dimension(array: Any, expected: str, name: str) -> None:
    # Check the dimension only. Preserve any common cosmological factors.
    if units.has_units(array):
        try:
            array.units.ratio(expected, a=1, h=1)
        except units.UnitsException as exc:
            raise ValueError(f"Incompatible {name} units.") from exc


def _catalogue(positions: ArrayLike, masses: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    raw = np.asarray(positions)
    if raw.ndim != 2 or raw.shape[1] != 3 or raw.dtype.kind not in "iuf":
        raise ValueError("Expected a real (N, 3) position array.")
    pos = np.where(np.ma.getmaskarray(positions), np.nan, raw.astype(float, copy=False))
    mass = _real_column(masses, "masses")
    if len(mass) != len(pos):
        raise ValueError("Provide one mass per position.")
    _check_dimension(positions, "kpc", "position")
    _check_dimension(masses, "Msol", "mass")
    return pos, mass


def _search_space(
    coordinates: np.ndarray,
    rows: np.ndarray,
    ref: np.ndarray,
    length: float,
    scale: float,
    positions: ArrayLike,
    sightline_axis: int | None,
    half_depth: Any,
) -> tuple[np.ndarray, np.ndarray, Callable[[int, np.ndarray], np.ndarray] | None]:
    """Count eligible objects without materializing the slab for each target."""
    member = np.isin(rows, ref)
    if (sightline_axis is None) != (half_depth is None):
        raise ValueError("Provide sightline_axis and half_depth together.")
    if sightline_axis is None:
        return coordinates, len(ref) - member, None
    axis = as_integer(sightline_axis, "sightline_axis", 0)
    depth = _column_number(half_depth, positions, "half_depth")
    if axis > 2 or depth <= 0:
        raise ValueError("Use sightline_axis 0, 1 or 2 and a positive half_depth.")
    projected = np.delete(coordinates, axis, axis=1)
    if depth >= length / 2:
        return projected, len(ref) - member, None

    box, limit = length / scale, depth / scale
    z = coordinates[:, axis]
    tree = cKDTree(z[ref, None], boxsize=box)
    counts = tree.query_ball_point(z[rows, None], limit, p=np.inf, return_length=True)

    def in_slab(row: int, candidates: np.ndarray) -> np.ndarray:
        dz = np.abs(z[candidates] - z[row])
        return np.minimum(dz, box - dz) <= limit

    return projected, counts - member, in_slab


def _distances(
    tree: cKDTree,
    reference: np.ndarray,
    origin: np.ndarray,
    row: int,
    mass: np.ndarray,
    max_mass: float,
    order: int,
    available: int,
    in_slab: Callable[[int, np.ndarray], np.ndarray] | None,
) -> tuple[np.ndarray, int | None, float]:
    """Expand the k-NN search until the nearest larger object and all ties are known."""
    k = min(order + 1, len(reference))
    while True:
        distance, local = tree.query(origin, k=k)
        distance = np.atleast_1d(distance)
        found = reference[np.atleast_1d(local)]
        # The target may be absent. A separate object at the same position counts.
        farthest = distance[-1]
        keep = found != row
        if in_slab is not None:
            keep &= in_slab(row, found)
        distance, found = distance[keep], found[keep]
        complete = len(found) == available or k == len(reference)
        larger = mass[found] > mass[row]
        if larger.any() and (complete or len(found) >= order):
            first = distance[larger][0]
            if complete or farthest > first:
                nearest = np.min(found[larger & (distance == first)])
                return distance, int(nearest), first
        if complete or (mass[row] >= max_mass and len(found) >= order):
            return distance, None, np.nan
        k = min(k * 2, len(reference))


def neighbour_environment(
    positions: ArrayLike,
    masses: ArrayLike,
    *,
    boxsize: Any,
    radius: Any,
    targets: ArrayLike | None = None,
    neighbours: ArrayLike | None = None,
    orders: Sequence[int] = (3, 5, 10),
    isolation_ratio: float = 0.1,
    ids: Iterable[Hashable] | None = None,
    sightline_axis: int | None = None,
    half_depth: Any = None,
) -> NeighbourEnvironment:
    """Measure periodic nearest neighbours and companions within a fixed aperture.

    Provide one common (N, 3) catalogue, one mass per object and a positive
    cubic box length. Coordinates may cross the periodic boundary. Bare
    lengths share the coordinate units and masses share one mass unit.
    Only selected rows must have complete data. Use positive target masses
    and nonnegative neighbour masses.

    Pass unique integer rows or boolean masks to select the targets and
    their reference population independently. Each defaults to the entire
    catalogue. Self exclusion uses original row identity. Object labels
    default to row numbers. To retain a detached Study's identity supply
    `ids=table.objects` alongside its aligned columns.

    For a projected cylinder, set `sightline_axis` to 0, 1 or 2 and specify
    a positive `half_depth` in the coordinate units or a compatible length.
    Include only objects whose minimum-image separation along that axis
    is at most half_depth. All distances then use the two transverse axes.
    A depth of half a box or more includes every reference object once.
    Omit both arguments for ordinary three-dimensional distances.

    `available` is the reference size after depth and self exclusion. The k-th distance
    is NaN for fewer than k neighbours. The nearest strictly more massive
    object is searched over the eligible reference population. Equal distances
    prefer the lowest original row. Absence gives None and a NaN distance.

    `count` and `max_mass_ratio` use distances <= radius. The ratio is
    companion mass divided by target mass, and is NaN for empty apertures.
    A target is isolated if no object in the aperture reaches isolation_ratio.
    """
    pos, mass = _catalogue(positions, masses)
    size = len(pos)
    unit = getattr(positions, "units", None)
    length = _column_number(boxsize, positions, "boxsize")
    aperture = _column_number(radius, positions, "radius")
    threshold = _number(isolation_ratio, None, "isolation_ratio")
    if length <= 0 or aperture <= 0 or threshold < 0:
        raise ValueError("Box length and radius must be positive, isolation_ratio nonnegative.")
    ranks = tuple(as_integer(k, "order") for k in orders)
    if not ranks or len(set(ranks)) != len(ranks):
        raise ValueError("Expected distinct positive neighbour orders.")
    keys = _identities(ids, size)
    rows = _rows(targets, size, "targets")
    ref = _rows(neighbours, size, "neighbours")
    used = np.concatenate((rows, ref))
    if not np.isfinite(pos[used]).all() or not np.isfinite(mass[used]).all():
        raise ValueError("Selected masses and positions must be finite.")
    if np.any(mass[rows] <= 0) or np.any(mass[ref] < 0):
        raise ValueError("Target masses must be positive and neighbour masses nonnegative.")

    def distance_column() -> np.ndarray:
        blank = np.full(len(rows), np.nan)
        return SimArray(blank, unit, sim=getattr(positions, "sim", None)) if unit is not None else blank

    # Exact binary scaling prevents overflow or underflow in squared KD-tree
    # distances. A tiny negative coordinate can round to L after wrapping.
    scale = np.ldexp(1.0, np.frexp(length)[1] - 1)
    pos[used] = ((pos[used] % length) % length) / scale
    pos, available, in_slab = _search_space(pos, rows, ref, length, scale, positions, sightline_axis, half_depth)
    tree = cKDTree(pos[ref], boxsize=length / scale)
    largest = mass[ref].max(initial=0.0)
    count = np.zeros(len(rows), dtype=np.intp)
    distances = {k: distance_column() for k in ranks}
    nearest: list[Hashable | None] = [None] * len(rows)
    nearest_distance = distance_column()
    ratio = np.full(len(rows), np.nan)
    for i, row in enumerate(rows):
        if not available[i]:
            continue
        local = tree.query_ball_point(pos[row], min(aperture, length) / scale)
        close = ref[local]
        close = close[close != row]
        if in_slab is not None:
            close = close[in_slab(row, close)]
        count[i] = len(close)
        if close.size:
            ratio[i] = mass[close].max() / mass[row]
        found, index, distance = _distances(tree, ref, pos[row], row, mass, largest, max(ranks), available[i], in_slab)
        for k in ranks:
            if k <= len(found):
                distances[k][i] = found[k - 1] * scale
        if index is not None:
            nearest[i] = keys[index]
            nearest_distance[i] = distance * scale
    return NeighbourEnvironment(
        tuple(keys[i] for i in rows),
        available,
        count,
        distances,
        tuple(nearest),
        nearest_distance,
        ratio,
        ~(ratio >= threshold),
    )
