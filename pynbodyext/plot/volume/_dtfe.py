"""Construct a physical Delaunay mesh and evaluate its piecewise linear basis."""

from itertools import product

import numpy as np
from scipy.spatial import Delaunay, QhullError, cKDTree

from pynbodyext.util.voronoi import VoronoiIndex

from .transfer import _volume_kernel

_EPS = 256 * np.finfo(float).eps
_OCTANTS = np.array(list(product((0, 1), repeat=3)), dtype=np.intp)
_SHEAR = np.array([[0, 0.71, -0.49], [0, 0, 0.37], [0, 0, 0]])


def _images(index: VoronoiIndex, sites: np.ndarray, side: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Add only the halo needed to complete every vertex star in the fundamental box."""
    # A uniform cover gives a rigorous upper bound R on the empty-ball radius.
    # By the triangle inequality only images within 2R can share a tetrahedron
    # with a central vertex. The site's own translations bound its Voronoi cell
    # to half a period per axis, so at most one extra copy per direction is needed.
    if len(sites) * 27 > np.iinfo(np.int32).max:
        raise ValueError("Periodic DTFE image indices would exceed the Qhull integer range.")
    width = side
    if len(sites) >= 64:
        assert index.side is not None
        n = min(64, int(np.ceil(np.cbrt(len(sites)))))
        centers = (np.indices((n, n, n)).reshape(3, -1).T + 0.5) * (index.side / n)
        distance, _ = index.tree.query(centers)
        width = np.minimum(side, 2 * distance.max() / index.side.max() + np.linalg.norm(side) / n + 1e-10)
    ids = [np.arange(len(sites))]
    shifts = [np.zeros_like(sites, dtype=np.int8)]
    for step in product((-1, 0, 1), repeat=3):
        if not any(step):
            continue
        take = np.ones(len(sites), dtype=bool)
        for k, shift in enumerate(step):
            if shift > 0:
                take &= sites[:, k] <= width[k]
            elif shift < 0:
                take &= sites[:, k] >= side[k] - width[k]
        neighbors = np.flatnonzero(take)
        if len(neighbors):
            ids.append(neighbors)
            shifts.append(np.broadcast_to(np.asarray(step, dtype=np.int8), (len(neighbors), 3)))
    return np.concatenate(ids), np.concatenate(shifts)


def _det(tetra: np.ndarray) -> np.ndarray:
    """Six times the unsigned tetrahedron volume."""
    return np.abs(np.linalg.det(tetra[:, 1:] - tetra[:, :1]))


def _resolved(tetra: np.ndarray) -> bool:
    """Flat cells can bridge mismatched diagonals. Never just discard them."""
    span = np.ptp(tetra, axis=1).max(axis=1)
    return bool(np.all(_det(tetra) > _EPS * span**3))


def _tessellate(points: np.ndarray, skew: float) -> np.ndarray:
    if len(points) < 4 or len(points) > np.iinfo(np.int32).max:
        raise ValueError("DTFE needs a three-dimensional point set within the Qhull index range.")
    # A tiny affine shear breaks cospherical ties consistently across translated
    # cells. The physical empty spheres, volumes and interpolation all use the
    # original coordinates. No vertex is independently jittered.
    if skew:
        points = points @ (np.eye(3) + skew * _SHEAR)
    try:
        return Delaunay(points).simplices
    except QhullError as exc:
        raise ValueError("Cannot resolve a three-dimensional DTFE mesh.") from exc


def _finite(sites: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    for skew in (0.0, 1.0e-10, 1.0e-8):
        ids = _tessellate(sites, skew)
        tetra = sites[ids]
        if _resolved(tetra):
            if skew:
                _check_empty_spheres(cKDTree(sites), tetra)
            return ids.astype(np.intp), tetra
    raise ValueError("Cannot resolve nondegenerate three-dimensional DTFE simplices.")


def _canonical(
    points: np.ndarray, simplices: np.ndarray, ids: np.ndarray, shifts: np.ndarray, count: int
) -> np.ndarray | None:
    """Identify translated simplices by their corner IDs and relative image offsets."""
    central = (simplices < count).sum(axis=1)
    cells = simplices[central > 0]
    multiplicity = central[central > 0]
    if not _resolved(points[cells]):
        return None
    offsets = shifts[cells]
    offsets -= offsets.min(axis=1, keepdims=True)
    if not len(cells) or np.any(offsets > 1):
        return None
    keys = ids[cells] + (offsets @ np.array([4, 2, 1], dtype=np.intp)) * count
    keys.sort(axis=1)
    unique, inverse = np.unique(keys, axis=0, return_inverse=True)
    # Every corner contributes once from its complete central star. Inconsistent
    # diagonals in cospherical cells would make adjacent copies disagree.
    if np.any(np.bincount(inverse.ravel(), weights=multiplicity) != 4):
        return None
    return unique


def _periodic(index: VoronoiIndex, sites: np.ndarray, side: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ids, shifts = _images(index, sites, side)
    points = sites[ids] + shifts * side
    for skew in (0.0, 1.0e-10, 1.0e-8, 1.0e-6):
        cells = _tessellate(points, skew)
        keys = _canonical(points, cells, ids, shifts, len(sites))
        if keys is not None:
            owners = keys % len(sites)
            corners = sites[owners] + side * _OCTANTS[keys // len(sites)]
            if skew:
                _check_empty_spheres(cKDTree(sites, boxsize=side), corners)
            return owners, corners
    raise ValueError("Periodic DTFE could not resolve matching tetrahedra across box faces.")


def _check_empty_spheres(tree: cKDTree, tetra: np.ndarray) -> None:
    """Reject a tie-break that changes a resolved Euclidean Delaunay predicate."""
    delta = tetra[:, 1:] - tetra[:, :1]
    rhs = np.sum(delta**2, axis=2) / 2
    try:
        offset = np.linalg.solve(delta, rhs[..., None])[..., 0]
    except np.linalg.LinAlgError as exc:
        raise ValueError("Unresolved DTFE tetrahedron.") from exc
    radius, _ = tree.query(tetra[:, 0] + offset)
    if np.any(np.linalg.norm(offset, axis=1) > radius + 1.0e-10):
        raise ValueError("DTFE encountered geometrically ambiguous cells.")


def _expand(owners: np.ndarray, tetra: np.ndarray, side: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Add translated sampling copies after the single-period mass integration."""
    crossing = tetra.max(axis=1) > side
    cells = [tetra]
    labels = [owners]
    for shift in _OCTANTS[1:]:
        mask = np.all(crossing[:, shift != 0], axis=1)
        if np.any(mask):
            cells.append(tetra[mask] - side * shift)
            labels.append(owners[mask])
    return np.concatenate(labels), np.concatenate(cells)


class _Locator:
    """Batched NumPy barycentric coordinates with a tree over tetrahedron bounds."""

    def __init__(self, tetra: np.ndarray) -> None:
        self.origin = tetra[:, 3]
        self.gradient = np.linalg.inv(tetra[:, :3] - tetra[:, 3:])
        low, high = tetra.min(axis=1), tetra.max(axis=1)
        self.tree = cKDTree((low + high) / 2)
        self.radius = np.max(high - low) / 2 + _EPS

    def locate(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        rows = np.full(len(points), -1, dtype=np.intp)
        weights = np.zeros((len(points), 4))
        step = max(1, 200000 // len(self.origin))
        for start in range(0, len(points), step):
            neighbors = self.tree.query_ball_point(points[start : start + step], self.radius, p=np.inf)
            i = np.repeat(np.arange(start, start + len(neighbors)), [len(n) for n in neighbors])
            if len(i):
                j = np.concatenate(neighbors).astype(np.intp)
                bary = np.einsum("ij,ijk->ik", points[i] - self.origin[j], self.gradient[j])
                w = np.column_stack((bary, 1 - bary.sum(axis=1)))
                inside = np.all((w >= -_EPS) & (w <= 1 + _EPS), axis=1)
                valid = w[inside]
                valid[valid <= _EPS] = 0
                rows[i[inside]] = j[inside]
                weights[i[inside]] = valid / valid.sum(axis=1, keepdims=True)
        return rows, weights


class DelaunayMesh:
    """Linear tetrahedral basis in a finite convex hull or an orthogonal periodic box.

    volumes[i] is the integral of vertex i's hat function in kpc cubed.
    Dividing a vertex mass by that volume gives its DTFE density. Sampling
    this density at arbitrary points alone gives no discrete mass guarantee.
    """

    def __init__(self, index: VoronoiIndex) -> None:
        self._side = index.side
        if self._side is None:
            self._origin = index.sites.min(axis=0)
            self._scale = np.max(index.sites - self._origin)
            if not 0 < self._scale < np.inf:
                raise ValueError("DTFE requires a three-dimensional domain.")
            sites = (index.sites - self._origin) / self._scale
            owners, tetra = _finite(sites)
        else:
            self._origin = np.zeros(3)
            self._scale = np.max(self._side)
            sites = index.sites / self._scale
            side = self._side / self._scale
            owners, tetra = _periodic(index, sites, side)
        determinant = _det(tetra)
        integral = np.bincount(owners.ravel(), weights=np.repeat(determinant / 24, 4), minlength=len(sites))
        if self._side is not None:
            if not np.isclose(integral.sum(), side.prod(), atol=0, rtol=5e-12):
                raise ValueError("DTFE simplices do not tile exactly one period.")
            owners, tetra = _expand(owners, tetra, side)
        self.volumes = integral * self._scale * self._scale * self._scale
        if not np.all(np.isfinite(self.volumes) & (self.volumes > 0)):
            raise ValueError("Unresolved DTFE vertex volumes.")
        self.volumes.flags.writeable = False
        self._owners = owners
        factory = _volume_kernel("DelaunayLocator")
        self._locator = (factory or _Locator)(np.ascontiguousarray(tetra))

    def weights(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return positive sparse barycentric rows, empty outside the finite hull."""
        if np.ma.is_masked(points):
            raise ValueError("DTFE query positions cannot be masked.")
        xyz = np.asarray(points)
        if xyz.ndim != 2 or xyz.shape[1] != 3 or xyz.dtype.kind not in "iuf" or not np.isfinite(xyz).all():
            raise ValueError("Expected finite (n,3) DTFE queries.")
        if self._side is not None:
            xyz = xyz % self._side
        xyz = np.ascontiguousarray((xyz - self._origin) / self._scale, dtype=float)
        rows, w = self._locator.locate(xyz)
        if self._side is not None and np.any(rows < 0):
            raise ValueError("Unresolved DTFE query in a periodic box.")
        i, j = np.nonzero(w > 0)
        offsets = np.r_[0, np.cumsum(np.bincount(i, minlength=len(xyz)))]
        return offsets, self._owners[rows[i], j], w[i, j]
