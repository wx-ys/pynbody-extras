"""Construct a physical Delaunay mesh and evaluate its piecewise linear basis."""

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from itertools import permutations, product

import numpy as np
from scipy.spatial import Delaunay, QhullError, cKDTree

from pynbodyext.util.voronoi import VoronoiIndex

from .transfer import _volume_kernel

_EPS = 256 * np.finfo(float).eps
_OCTANTS = np.array(list(product((0, 1), repeat=3)), dtype=np.intp)
_SHEAR = np.array([[0, 0.71, -0.49], [0, 0, 0.37], [0, 0, 0]])
_SHIFTS = np.array(list(product((-1, 0, 1), repeat=3)), dtype=np.int8)
_BLOCK_SIZE = 16384
_CHECK_SIZE = 32768


def _blocks(sites: np.ndarray, ids: np.ndarray) -> Iterator[np.ndarray]:
    """Visit disjoint, spatially compact sets of central vertices."""
    if len(ids) <= _BLOCK_SIZE:
        yield ids
        return
    axis = int(np.argmax(np.ptp(sites[ids], axis=0)))
    mid = len(ids) // 2
    order = ids[np.argpartition(sites[ids, axis], mid)]
    yield from _blocks(sites, order[:mid])
    yield from _blocks(sites, order[mid:])


def _halo(index: VoronoiIndex, side: np.ndarray) -> np.ndarray:
    """Compute sufficient image widths for any block in the fundamental box."""
    # A uniform cover gives a rigorous upper bound R on the empty-ball radius.
    # By the triangle inequality only images within 2R can share a tetrahedron
    # with a central vertex. The site's own translations bound its Voronoi cell
    # to half a period per axis, so at most one extra copy per direction is needed.
    assert index.side is not None
    if len(index.sites) < 64:
        return side
    n = min(64, int(np.ceil(np.cbrt(len(index.sites)))))
    centers = (np.indices((n, n, n)).reshape(3, -1).T + 0.5) * (index.side / n)
    distance, _ = index.tree.query(centers)
    diameter = 2 * distance.max() / index.side.max() + np.linalg.norm(side) / n
    return np.minimum(side, diameter * (1 + 4e-6))


def _images(
    sites: np.ndarray, side: np.ndarray, core: np.ndarray, low: np.ndarray, high: np.ndarray, limit: int | None
) -> tuple[np.ndarray, np.ndarray] | None:
    """Put central vertices first, then include all images within the halo."""
    ids = [core]
    shifts = [np.zeros((len(core), 3), dtype=np.int8)]
    for step in product((-1, 0, 1), repeat=3):
        # Keep a site's own translated copies even at a halo edge, where
        # subtracting then adding a period can round past the original site.
        lo = low - side * step - _EPS
        hi = high - side * step + _EPS
        if np.any(lo >= side) or np.any(hi < 0):
            continue
        take = np.ones(len(sites), dtype=bool)
        for k in range(3):
            if lo[k] > 0:
                take &= sites[:, k] >= lo[k]
            if hi[k] < side[k]:
                take &= sites[:, k] <= hi[k]
        if not any(step):
            take[core] = False
        neighbors = np.flatnonzero(take).astype(np.uint32)
        if len(neighbors):
            ids.append(neighbors)
            if limit is not None and sum(map(len, ids)) > limit:
                return None
            shifts.append(np.broadcast_to(np.asarray(step, dtype=np.int8), (len(neighbors), 3)))
    return np.concatenate(ids), np.concatenate(shifts)


def _det(tetra: np.ndarray) -> np.ndarray:
    """Six times the unsigned tetrahedron volume."""
    return np.abs(np.linalg.det(tetra[:, 1:] - tetra[:, :1]))


def _resolved(tetra: np.ndarray) -> bool:
    """Flat cells can bridge mismatched diagonals. Never just discard them."""
    span = np.ptp(tetra, axis=1).max(axis=1)
    return bool(np.all(_det(tetra) > _EPS * span**3))


def _tessellate(points: np.ndarray, skew: float, core_size: int = 0) -> np.ndarray:
    if len(points) < 4 or len(points) > np.iinfo(np.int32).max:
        raise ValueError("DTFE needs a three-dimensional point set within the Qhull index range.")
    # A tiny affine shear breaks cospherical ties consistently across translated
    # cells. The physical empty spheres, volumes and interpolation all use the
    # original coordinates. No vertex is independently jittered.
    if skew:
        points = points @ (np.eye(3) + skew * _SHEAR)
    try:
        tri = Delaunay(points)
        if core_size and (np.any(tri.convex_hull < core_size) or np.any(tri.coplanar[:, 0] < core_size)):
            raise ValueError("Incomplete periodic DTFE star.")
        return tri.simplices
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
    cells: np.ndarray, ids: np.ndarray, shifts: np.ndarray, count: int, core_size: int
) -> tuple[np.ndarray, np.ndarray] | None:
    """Keep resolved keys directly. Only boundary tetrahedra need global matching."""
    offsets = shifts[cells]
    offsets -= offsets.min(axis=1, keepdims=True)
    if not len(cells) or np.any(offsets > 1):
        return None
    keys = ids[cells]
    codes = offsets @ np.array([4, 2, 1], dtype=np.int8)
    keys += np.uint32(count) * codes.astype(np.uint32)
    keys.sort(axis=1)
    multiplicity = (cells < core_size).sum(axis=1, dtype=np.uint8)
    boundary = multiplicity < 4
    # Four uint32 keys and one byte of multiplicity. Sorting these records
    # groups equal keys without a mesh-sized permutation or inverse index.
    records = np.empty((np.count_nonzero(boundary), 17), dtype=np.uint8)
    records[:, :16] = keys[boundary].view(np.uint8)
    records[:, 16] = multiplicity[boundary]
    return keys[~boundary], records


def _merge(records: list[np.ndarray]) -> np.ndarray | None:
    """Every translated simplex must occur once per corner, including image seams."""
    data = np.concatenate(records)
    records.clear()
    if not len(data):
        return np.empty((0, 4), dtype=np.uint32)
    data.view("V17").ravel().sort()
    labels = data[:, :16].view("V16")[:, 0]
    starts = np.r_[0, np.flatnonzero(labels[1:] != labels[:-1]) + 1]
    if np.any(np.add.reduceat(data[:, 16], starts, dtype=np.uint32) != 4):
        return None
    return data[starts, :16].view(np.uint32)


def _encoded(ids: np.ndarray, shifts: np.ndarray, count: int) -> np.ndarray:
    return (shifts.astype(np.int64) + 1) @ np.array([9, 3, 1], dtype=np.int64) * count + ids


def _enlarge(ids: np.ndarray, shifts: np.ndarray, missing: np.ndarray, count: int) -> tuple[np.ndarray, np.ndarray]:
    extra = np.setdiff1d(missing, _encoded(ids, shifts, count))
    return np.r_[ids, (extra % count).astype(np.uint32)], np.vstack((shifts, _SHIFTS[extra // count]))


def _missing(tetra: np.ndarray, low: np.ndarray, high: np.ndarray, index: VoronoiIndex) -> np.ndarray:
    """A closed star is complete when all its circumspheres are globally empty."""
    assert index.side is not None
    center, radius = _spheres(tetra)
    outside = np.any((center - radius[:, None] < low) | (center + radius[:, None] > high), axis=1)
    scale = index.side.max()
    position = center[outside] * scale
    distance, ids = index.tree.query(position)
    closer = radius[outside] > distance / scale + _EPS
    ids = ids[closer]
    shifts = np.rint((position[closer] - index.sites[ids]) / index.side)
    return _encoded(ids, np.clip(shifts, -1, 1), len(index.sites))


def _nearby(index: VoronoiIndex, core: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Seed sparse blocks without copying a dense cluster inside their bounding box."""
    assert index.side is not None
    points = index.sites[core]
    _, neighbors = index.tree.query(points, k=24)
    shifts = np.rint((points[:, None] - index.sites[neighbors]) / index.side)
    images = _encoded(neighbors.ravel(), shifts.reshape(-1, 3), len(index.sites))
    return _enlarge(core, np.zeros((len(core), 3), dtype=np.int8), images, len(index.sites))


def _stars(
    index: VoronoiIndex,
    sites: np.ndarray,
    side: np.ndarray,
    core: np.ndarray,
    width: np.ndarray,
    skew: float,
    *,
    refine: bool,
) -> tuple[np.ndarray, np.ndarray] | None:
    low, high = sites[core].min(axis=0) - width, sites[core].max(axis=0) + width
    limit = 5 * max(len(core), 256) if refine and (len(core) >= 256 or len(sites) > 65536) else None
    seed = _images(sites, side, core, low, high, limit)
    if seed is None:
        ids, shifts = _nearby(index, core)
        # No complete halo in this case. Certify every circumsphere.
        low, high = high, low
    else:
        ids, shifts = seed
    extent = np.ptp(sites[core], axis=0).max()
    try_local = 0 < extent < side.min() / 2
    anchored = False
    while True:
        points = sites[ids] + shifts * side
        # Keep Qhull's lifted coordinates local in zoom regions. Distant
        # images can erase a resolved predicate between closely spaced sites.
        local = points
        if refine:
            span = np.ptp(points, axis=0).max()
            if span > 0:
                local = (points - points.min(axis=0)) / span
        try:
            simplices = _tessellate(local, skew, len(core))
        except ValueError:
            if not refine or anchored:
                raise
            # Enclose an open star with nearby real generators first. Even
            # one distant anchor changes the precision of every lifted point.
            if try_local:
                assert index.side is not None
                center = (sites[core].max(axis=0) + sites[core].min(axis=0)) / 2
                corners = center + extent * (2 * _OCTANTS - 1)
                _, near = index.tree.query(corners * index.side.max())
                images = np.rint((corners - sites[near]) / side)
                anchors = _encoded(near, images, len(sites))
                try_local = False
            else:
                anchors = _encoded(np.full(8, core[0]), 2 * _OCTANTS - 1, len(sites))
                anchored = True
            ids, shifts = _enlarge(ids, shifts, anchors, len(sites))
            continue
        cells = simplices[np.any(simplices < len(core), axis=1)]
        del simplices
        missing = []
        for start in range(0, len(cells), _CHECK_SIZE):
            tetra = points[cells[start : start + _CHECK_SIZE]]
            if not _resolved(tetra):
                return None
            if refine:
                found = _missing(tetra, low, high, index)
                if len(found):
                    missing.append(found)
        if not missing:
            return _canonical(cells, ids, shifts, len(sites), len(core))
        count = len(ids)
        ids, shifts = _enlarge(ids, shifts, np.concatenate(missing), len(sites))
        if len(ids) == count:
            return None


def _block(
    index: VoronoiIndex,
    sites: np.ndarray,
    side: np.ndarray,
    core: np.ndarray,
    halo: np.ndarray,
    skew: float,
    depth: int = 0,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Try a smaller certified halo in dense regions, retaining the 2R bound as a fallback."""
    large = len(sites) > 65536
    if (len(core) < len(sites) or len(core) >= 512) and (not skew or large):
        span = np.ptp(sites[core], axis=0)
        spacing = np.cbrt(np.prod(span) / len(core))
        compact = np.minimum(halo, 3.2 * spacing)
        sparse = len(core) >= 256 and np.any(halo > 0.2 * side)
        if large or (spacing > 0 and (sparse or np.any(compact < 0.6 * halo))):
            try:
                result = _stars(index, sites, side, core, compact, skew, refine=True)
            except ValueError:
                result = None
            if result is not None:
                return result
            # A distant outlier can make the nominal 2R halo encompass a
            # whole dense galaxy. Shrink the spatial extent before expanding
            # the halo. Match all child boundary records in the global merge.
            if large and len(core) > 128 and depth < 12 and span.max() > 0:
                axis = int(np.argmax(span))
                x = sites[core, axis]
                lower = x < x.min() + span[axis] / 2
                if lower.any() and not lower.all():
                    left = _block(index, sites, side, core[lower], halo, skew, depth + 1)
                    right = _block(index, sites, side, core[~lower], halo, skew, depth + 1)
                    if left is None or right is None:
                        return None
                    return np.concatenate((left[0], right[0])), np.concatenate((left[1], right[1]))
    return _stars(index, sites, side, core, halo, skew, refine=False)


def _keys(
    index: VoronoiIndex, sites: np.ndarray, side: np.ndarray, halo: np.ndarray, skew: float, workers: int
) -> np.ndarray | None:
    def solve(core: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        return _block(index, sites, side, core, halo, skew)

    def results() -> Iterator[tuple[np.ndarray, np.ndarray] | None]:
        cores = _blocks(sites, np.arange(len(sites), dtype=np.uint32))
        if workers == 1 or len(sites) <= _BLOCK_SIZE:
            yield from map(solve, cores)
        else:
            # Preserve generator order regardless of Qhull completion order.
            with ThreadPoolExecutor(max_workers=workers) as pool:
                yield from pool.map(solve, cores)

    complete, partial = [], []
    for local in results():
        if local is None:
            return None
        interior, boundary = local
        complete.append(interior)
        partial.append(boundary)
    matched = _merge(partial)
    if matched is None:
        return None
    complete.append(matched)
    return np.concatenate(complete)


def _line_keys(sites: np.ndarray, axis: int) -> np.ndarray:
    """Triangulate the rectangular prisms of an axis-aligned periodic line.

    Each consecutive pair and its transverse images have a common empty
    sphere. The six monotone paths across each prism give matching diagonals
    on all faces, even when Qhull cannot resolve the cospherical ties.
    """
    count = len(sites)
    left = np.argsort(sites[:, axis]).astype(np.uint32)
    right = np.roll(left, -1)
    right[-1] += np.uint32(count * (4 >> axis))
    keys = np.empty((6, count, 4), dtype=np.uint32)
    for row, path in zip(keys, permutations(range(3)), strict=True):
        row[:, 0] = left
        offset = 0
        endpoint = left
        for j, k in enumerate(path, 1):
            if k == axis:
                endpoint = right
            else:
                offset += count * (4 >> k)
            row[:, j] = endpoint + np.uint32(offset)
    return keys.reshape(-1, 4)


def _periodic(index: VoronoiIndex, sites: np.ndarray, side: np.ndarray, workers: int) -> np.ndarray:
    if len(sites) * 8 > 1 + int(np.iinfo(np.uint32).max):
        raise ValueError("Periodic DTFE image indices would exceed the uint32 range.")
    varying = np.flatnonzero(np.ptp(index.sites, axis=0))
    if len(varying) == 1:
        return _line_keys(sites, int(varying[0]))
    halo = _halo(index, side)
    for skew in (0.0, 1.0e-10, 1.0e-8, 1.0e-6):
        keys = _keys(index, sites, side, halo, skew, workers)
        if keys is not None:
            if skew:
                tree = cKDTree(sites, boxsize=side)
                for start in range(0, len(keys), _CHECK_SIZE):
                    block = keys[start : start + _CHECK_SIZE]
                    corners = sites[block % len(sites)] + side * _OCTANTS[block // len(sites)]
                    _check_empty_spheres(tree, corners)
            return keys
    raise ValueError("Periodic DTFE could not resolve matching tetrahedra across box faces.")


def _spheres(tetra: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute physical circumcenters and radii in normalized coordinates."""
    delta = tetra[:, 1:] - tetra[:, :1]
    rhs = np.sum(delta**2, axis=2) / 2
    try:
        offset = np.linalg.solve(delta, rhs[..., None])[..., 0]
    except np.linalg.LinAlgError as exc:
        raise ValueError("Unresolved DTFE tetrahedron.") from exc
    return tetra[:, 0] + offset, np.linalg.norm(offset, axis=1)


def _check_empty_spheres(tree: cKDTree, tetra: np.ndarray) -> None:
    """Reject a tie-break that changes a resolved Euclidean Delaunay predicate."""
    centers, radii = _spheres(tetra)
    radius, _ = tree.query(centers)
    if np.any(radii > radius + 1.0e-10):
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

    def __init__(self, index: VoronoiIndex, *, workers: int = 1) -> None:
        self._side = index.side
        self._owners: np.ndarray | None = None
        compact = None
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
            # Scaling can round the last interior coordinate onto the open
            # upper wall. Keep the generator on the same side of the seam.
            np.minimum(sites, np.nextafter(side, 0.0), out=sites)
            keys = _periodic(index, sites, side, workers)
            compact = _volume_kernel("PeriodicDelaunayLocator")
            if compact is None:
                owners = (keys % len(sites)).astype(np.intp)
                tetra = sites[owners] + side * _OCTANTS[keys // len(sites)]
            else:
                self._locator = compact(np.ascontiguousarray(sites), side, keys)
                integral = np.asarray(self._locator.volumes)
            del keys
        if compact is None:
            determinant = _det(tetra)
            integral = np.bincount(owners.ravel(), weights=np.repeat(determinant / 24, 4), minlength=len(sites))
            if self._side is not None:
                owners, tetra = _expand(owners, tetra, side)
            self._owners = owners
            factory = _volume_kernel("DelaunayLocator")
            self._locator = (factory or _Locator)(np.ascontiguousarray(tetra))
        if self._side is not None:
            if not np.isclose(integral.sum(), side.prod(), atol=0, rtol=5e-12):
                raise ValueError("DTFE simplices do not tile exactly one period.")
        self.volumes = integral * self._scale * self._scale * self._scale
        if not np.all(np.isfinite(self.volumes) & (self.volumes > 0)):
            raise ValueError("Unresolved DTFE vertex volumes.")
        self.volumes.flags.writeable = False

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
        ids = rows[i, j] if self._owners is None else self._owners[rows[i], j]
        return offsets, ids, w[i, j]
