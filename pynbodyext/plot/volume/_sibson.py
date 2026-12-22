"""Build sparse three-dimensional Sibson weights in a finite or periodic box."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from scipy.spatial import QhullError

from pynbodyext.util.voronoi import VoronoiIndex

from .cells import _domain, _geometry, _vertices

if TYPE_CHECKING:
    from collections.abc import Iterator

_Row = tuple[np.ndarray, np.ndarray]
_Weights = tuple[np.ndarray, np.ndarray, np.ndarray]


def _rows(index: VoronoiIndex, points: np.ndarray, box: np.ndarray | None) -> Iterator[_Row]:
    """Compare old and new cell volumes using the SciPy geometry path.

    A generator can lose volume only within twice the greatest query-cell
    radius. Cache original volumes for those candidates within this batch.
    """
    n = len(index.sites)
    old: dict[int, float] = {}
    for requested in points:
        point = requested
        if index.side is not None:
            point = requested % index.side
            point[point == index.side] = 0
        distance, site = index.tree.query(point)
        if site >= n or not np.isfinite(distance):
            raise ValueError("Unresolved Sibson generator distance.")
        # Verify the periodic image in the original frame. An initial
        # modulo operation can perturb the last bit of a translated site.
        position = index.sites[site]
        if index.side is not None:
            position = position + np.rint((requested - position) / index.side) * index.side
        if distance == 0 or n == 1 or np.array_equal(position, requested):
            yield np.array([site], dtype=np.intp), np.ones(1)
            continue
        updated = VoronoiIndex(np.vstack((index.sites, point)), index.side)
        try:
            vertices = _vertices(updated, n, box)
        except QhullError as exc:
            raise ValueError("Could not resolve inserted Sibson cell. Recenter or rescale the geometry.") from exc
        radius = np.linalg.norm(vertices, axis=1).max()
        ids = np.array(sorted(index.tree.query_ball_point(point, 2 * radius * (1 + 1e-12))), dtype=np.intp)
        unknown = np.array([i for i in ids if i not in old], dtype=np.intp)
        if len(unknown):
            volumes = _geometry(index, box, unknown).volumes
            old.update(zip(unknown, np.asarray(volumes), strict=True))
        before = np.array([old[i] for i in ids])
        after = np.asarray(_geometry(updated, box, np.append(ids, n)).volumes)
        delta = before - after[:-1]
        # Reject unresolved volume losses. Suppress only round-off in
        # unchanged cells before dropping the zero entries.
        delta[np.abs(delta) <= 64 * np.finfo(float).eps * before] = 0
        total = delta.sum()
        if np.any(delta < 0) or not (total > 0 and abs(total - after[-1]) <= 1e-8 * after[-1]):
            raise ValueError("Unresolved Sibson cell overlap. Recenter or rescale the geometry.")
        keep = delta > 0
        yield ids[keep], delta[keep] / total


def weights(index: VoronoiIndex, points: np.ndarray, bounds: np.ndarray | None) -> _Weights:
    """Return CSR row offsets, generator IDs and fractions of each inserted cell."""
    points = np.require(points, dtype=float, requirements="A")
    if points.ndim != 2 or points.shape[1] != 3 or not np.all(np.isfinite(points)):
        raise ValueError("Supply finite (n, 3) Sibson query positions.")
    native = getattr(index._native, "sibson_weights", None)
    if native is not None:
        return native(points, bounds)
    box = _domain(index, bounds)
    if box is not None and (np.any(points < box[0]) or np.any(points > box[1])):
        raise ValueError("Sibson query lies outside the finite domain.")
    if not len(points):
        return np.zeros(1, dtype=np.intp), np.empty(0, dtype=np.intp), np.empty(0)
    ids, fractions = zip(*_rows(index, points, box), strict=True)
    offsets = np.cumsum([0, *map(len, ids)], dtype=np.intp)
    return offsets, np.concatenate(ids), np.concatenate(fractions)
