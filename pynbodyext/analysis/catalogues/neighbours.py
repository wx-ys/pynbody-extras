"""Three-dimensional and projected halo environments in a periodic simulation cube."""

from collections.abc import Callable, Hashable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from scipy.spatial import cKDTree

from pynbodyext.kernels.catalogue import (
    catalogue_ids,
    check_dimension,
    column_unit,
    column_values,
    cut_in_column,
    quantity_value,
    selected_rows,
    with_unit,
)
from pynbodyext.util._integers import as_integer

__all__ = ["NeighbourEnvironment", "neighbour_environment"]


@dataclass(frozen=True, slots=True)
class NeighbourEnvironment:
    """One row per target with distances in the units of the input positions.

    Attributes
    ----------
    targets : tuple
        Object identities in query order.
    available : ndarray
        Eligible reference count after self and depth exclusions.
    count : ndarray
        Number within the aperture, including its boundary.
    distances : dict
        Distance per target at each requested neighbour rank, NaN for missing ranks.
    nearest_more_massive : tuple
        Identity of the closest strictly more massive object or None per target.
    nearest_distance : ndarray
        Distance to that object or NaN.
    max_mass_ratio : ndarray
        Largest aperture companion mass divided by target mass, NaN for empty apertures.
    isolated : ndarray
        True where no in-aperture ratio reaches the isolation cut.

    See Also
    --------
    neighbour_environment : Search a periodic reference catalogue.

    Notes
    -----
    The nearest more massive companion can be outside the aperture used to test isolation.

    Examples
    --------
    >>> from pynbodyext.properties import neighbour_environment
    >>> env = neighbour_environment([[0, 0, 0], [9, 0, 0]], [2, 4], boxsize=10, radius=0.5, orders=(1,))
    >>> assert env.isolated[0] and env.nearest_distance[0] == 1
    """

    targets: tuple[Hashable, ...]
    available: np.ndarray
    count: np.ndarray
    distances: dict[int, np.ndarray]
    nearest_more_massive: tuple[Hashable | None, ...]
    nearest_distance: np.ndarray
    max_mass_ratio: np.ndarray
    isolated: np.ndarray


def _catalogue(positions: ArrayLike, masses: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    raw = np.asarray(positions)
    if raw.ndim != 2 or raw.shape[1] != 3 or raw.dtype.kind not in "iuf":
        raise ValueError("Expected a real (N, 3) position array.")
    # Position wrapping below needs writable storage. Masses are read only.
    pos = np.array(raw, dtype=float, copy=True)
    pos[np.ma.getmask(positions)] = np.nan
    mass = column_values(masses, "masses")
    # The strict mass rank must distinguish adjacent integer masses beyond 2**53.
    raw_mass = np.asarray(masses)
    if raw_mass.dtype.kind in "iu":
        mass = raw_mass
    if len(mass) != len(pos):
        raise ValueError("Provide one mass per position.")
    check_dimension(positions, "kpc", "position")
    check_dimension(masses, "Msol", "mass")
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
    depth = cut_in_column(half_depth, positions, "half_depth")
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

    Parameters
    ----------
    positions : array-like
        Catalogue coordinates of shape (N, 3).
    masses : array-like
        Mass per row in a single mass convention.
    boxsize : scalar
        Cubic periodic side length.
    radius : scalar
        Inclusive distance for aperture counts and companion mass ratios.
    targets : array-like, optional
        Rows or mask to measure, default all.
    neighbours : array-like, optional
        Rows or mask eligible as companions, default all.
    orders : sequence of int
        Positive ranks measured over eligible companions, default (3, 5, 10).
    isolation_ratio : float
        Companion to target mass threshold for isolation, default 0.1.
    ids : iterable, optional
        Unique labels per catalogue row.
    sightline_axis : int, optional
        Axis to project out, with 0, 1 and 2 denoting x, y and z.
    half_depth : scalar, optional
        Inclusive half-depth of a projected cylinder.

    Returns
    -------
    NeighbourEnvironment
        Per-target counts, rank distances, closest heavier object and aperture diagnostics in target
        order.

    See Also
    --------
    neighbour_density : Convert the retained rank distances into number densities.

    Notes
    -----
    For each coordinate difference d and box side L, subtract the nearest integer multiple of L
    before computing Euclidean distance.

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

    Examples
    --------
    >>> from pynbodyext.properties import neighbour_environment
    >>> env = neighbour_environment([[0, 0, 0], [9, 0, 0]], [2, 4], boxsize=10, radius=1, orders=(1,))
    >>> assert list(env.count) == [1, 1] and env.max_mass_ratio[0] == 2
    >>> assert env.nearest_more_massive == (1, None)
    """
    pos, mass = _catalogue(positions, masses)
    size = len(pos)
    unit = column_unit(positions)
    length = cut_in_column(boxsize, positions, "boxsize")
    aperture = cut_in_column(radius, positions, "radius")
    threshold = quantity_value(isolation_ratio, None, "isolation_ratio")
    if length <= 0 or aperture <= 0 or threshold < 0:
        raise ValueError("Box length and radius must be positive, isolation_ratio nonnegative.")
    ranks = tuple(as_integer(k, "order") for k in orders)
    if not ranks or len(set(ranks)) != len(ranks):
        raise ValueError("Expected distinct positive neighbour orders.")
    keys = catalogue_ids(ids, size)
    rows = selected_rows(targets, size, "targets")
    ref = selected_rows(neighbours, size, "neighbours")
    used = np.concatenate((rows, ref))
    missing = np.ma.getmask(masses)
    if (
        (isinstance(missing, np.ndarray) and missing[used].any())
        or not np.isfinite(pos[used]).all()
        or not np.isfinite(mass[used]).all()
    ):
        raise ValueError("Selected masses and positions must be finite.")
    if np.any(mass[rows] <= 0) or np.any(mass[ref] < 0):
        raise ValueError("Target masses must be positive and neighbour masses nonnegative.")

    def distance_column() -> np.ndarray:
        blank = np.full(len(rows), np.nan)
        return with_unit(blank, unit, source=positions)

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
