"""Finite and periodic Voronoi cell moments in physical coordinates."""

from dataclasses import dataclass
from typing import Any

import numpy as np
from pynbody.array import SimArray
from scipy.spatial import ConvexHull, HalfspaceIntersection, QhullError

from pynbodyext.util.arrays import lengths_in_kpc
from pynbodyext.util.voronoi import VoronoiIndex

__all__ = ["CellGeometry"]


@dataclass(frozen=True, slots=True, eq=False)
class CellGeometry:
    """Cell volumes (kpc³), volume centroids and bounding radii (kpc).

    Attributes
    ----------
    volumes : SimArray
        Cell volumes in kpc³ in generator order.
    centroids : SimArray
        Volume-weighted xyz centroids in kpc, shape (N, 3).
    radii : SimArray
        Bounding radii about the centroids in kpc.

    See Also
    --------
    VoronoiVolume : Compute the geometry of measured sites.

    Notes
    -----
    Each periodic centroid follows the unwrapped image of its generator
    in the fundamental box. Radii enclose all vertices about that centroid.

    The radius bounds the cell and generally differs from the radius of a sphere
    with the same volume. Compare summed volumes to the domain volume.

    Examples
    --------
    Use mesh, a measured periodic Voronoi volume with side length 2 kpc.

    >>> from pynbodyext.imaging.volume import CellGeometry
    >>> import numpy as np
    >>> c = mesh.cell_geometry()
    >>> assert isinstance(c, CellGeometry) and np.isclose(c.volumes.sum(), 8)
    """

    volumes: SimArray
    centroids: SimArray
    radii: SimArray


def _domain(index: VoronoiIndex, bounds: Any) -> np.ndarray | None:
    if index.side is not None:
        if bounds is not None:
            raise ValueError("Periodic volumes use boxsize instead of finite bounds.")
        return None
    if bounds is None:
        raise ValueError("Supply finite Voronoi bounds as [lower_xyz, upper_xyz] or a periodic boxsize.")
    box = lengths_in_kpc(bounds).copy()
    if box.shape != (2, 3) or np.any(box[0] >= box[1]):
        raise ValueError("Supply increasing (2, 3) Voronoi bounds.")
    if np.any(index.sites < box[0]) or np.any(index.sites > box[1]):
        raise ValueError("All generators must be inside the domain bounds.")
    return box


def _vertices(index: VoronoiIndex, i: int, box: np.ndarray | None) -> np.ndarray:
    """Intersect bisector half-spaces relative to a site using SciPy.

    A competitor can be closer anywhere in a convex polyhedron only if
    it is closer at a vertex, since squared distance differences are affine.
    Add the missing bisectors there, keeping memory local even when a
    cell spans the space between two dense clouds.
    """
    p, side = index.sites[i], index.side
    if side is None:
        assert box is not None
        low, high = box - p
    else:
        # The six faces are the bisectors with the site's own nearest images.
        low, high = -0.5 * side, 0.5 * side
    walls = np.column_stack((np.vstack((-np.eye(3), np.eye(3))), np.r_[low, -high]))
    count = min(len(index.sites), 32)
    _, ids = index.tree.query(p, k=np.arange(1, count + 1))
    vectors = index.sites[ids[ids != i]] - p
    if side is not None:
        vectors -= np.rint(vectors / side) * side
    # A generator on a wall needs a strictly interior Qhull seed. Stay
    # within a quarter of the nearest competitor distance about the site.
    inside = np.zeros(3)
    if np.any(low == 0) or np.any(high == 0):
        step = min(np.min(high - low), np.linalg.norm(vectors, axis=1).min(initial=np.inf)) / 8
        inside[low == 0] = step
        inside[high == 0] = -step
    while True:
        length = np.linalg.norm(vectors, axis=1)
        planes = np.column_stack((vectors / length[:, None], -length / 2))
        poly = HalfspaceIntersection(np.vstack((walls, planes)), inside)
        vertices = poly.intersections
        _, nearby = index.tree.query(vertices + p)
        other = index.sites[nearby] - p
        if side is not None:
            other += np.rint((vertices - other) / side) * side
        closer = np.linalg.norm(vertices - other, axis=1) < (1 - 64 * np.finfo(float).eps) * np.linalg.norm(
            vertices, axis=1
        )
        if not np.any(closer):
            return vertices
        enlarged = np.unique(np.vstack((vectors, other[closer])), axis=0)
        if len(enlarged) == len(vectors):
            # Only already included planes differ at roundoff level.
            return vertices
        vectors = enlarged


def _geometry(index: VoronoiIndex, box: np.ndarray | None, ids: np.ndarray) -> CellGeometry:
    compute = getattr(index._native, "cell_geometry", None)
    if compute is not None:
        volumes, centers, radii = compute(ids, box)
    else:
        volumes = np.empty(len(ids))
        centers = np.empty((len(ids), 3))
        radii = np.empty(len(ids))
        for row, i in enumerate(ids):
            try:
                vertices = _vertices(index, int(i), box)
                faces = vertices[ConvexHull(vertices).simplices]
            except QhullError as exc:
                raise ValueError(f"Could not resolve the geometry of Voronoi cell {i}.") from exc
            # Each boundary triangle and the local origin enclose a tetrahedron.
            weights = np.abs(np.linalg.det(faces))
            volumes[row] = weights.sum() / 6
            center = np.average(faces.sum(axis=1), axis=0, weights=weights) / 4
            centers[row] = index.sites[i] + center
            radii[row] = np.linalg.norm(vertices - center, axis=1).max()
    if (
        not np.all(np.isfinite(centers))
        or not np.all(np.isfinite(volumes) & (volumes > 0))
        or not np.all(np.isfinite(radii) & (radii > 0))
    ):
        raise ValueError("Expected finite, nondegenerate Voronoi cells.")
    result = CellGeometry(
        SimArray(volumes, "kpc^3", copy=False), SimArray(centers, "kpc", copy=False), SimArray(radii, "kpc", copy=False)
    )
    for data in (result.volumes, result.centroids, result.radii):
        data.flags.writeable = False
    return result
