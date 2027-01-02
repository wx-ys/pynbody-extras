"""Threshold hierarchies, oriented triangular surfaces and transport across them."""

from collections.abc import Mapping
from dataclasses import dataclass
from itertools import permutations, product
from typing import Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from pynbodyext.kernels.grids import sample_grid
from pynbodyext.util._integers import check_integer
from pynbodyext.util.arrays import (
    array_unit_context,
    array_unit_source,
    increasing_edges as _boundaries,
    lengths_in_kpc as _lengths,
    physical_unit,
    quantity_scale,
    quantity_values,
    required_array,
    scalar_in_units as _scalar,
    scaled_values,
)
from pynbodyext.util.rays import _axes

__all__ = [
    "ClumpTree",
    "clump_tree",
    "grid_clumps",
    "iso_surface",
    "triangular_surface",
    "surface_mass_flux",
    "surface_volume_flux",
    "check_group_grid",
    "freeze_grid_cut",
    "checked_surface",
    "surface_orientation",
]

_XYZ = ("x", "y", "z")


def _spatial_axes(grid: Mapping[str, Any]) -> tuple[str, ...]:
    if "velocity_edges" in grid:
        raise ValueError("Use a spatial xyz grid without velocity channels.")
    return _axes(grid)


def _grid_edges(grid: Mapping[str, Any]) -> tuple[np.ndarray, ...]:
    _spatial_axes(grid)
    if grid.get("periodic", False):
        raise ValueError("Unwrap a periodic grid and supply the desired finite region first.")
    edges = tuple(_boundaries(_lengths(v), "grid edges") for v in grid["edges"])
    if len(edges) != 3 or any(len(e) < 2 for e in edges):
        raise ValueError("Expected three nonempty grid axes.")
    return edges


def _same_positions(expected: np.ndarray, actual: np.ndarray, size: Any) -> bool:
    """Allow small local errors and one rounding step only for unambiguous matches."""
    if expected.shape != actual.shape:
        return False
    distance = np.abs(actual - expected)
    adjacent = np.nextafter(expected, actual) == actual
    return bool(np.all((distance <= 1e-12 * size) | (adjacent & (distance < size / 2))))


def _check_grid_alignment(grid: Mapping[str, Any], edges: tuple[np.ndarray, ...], other: Mapping[str, Any]) -> None:
    """Compare absolute positions with a tolerance bounded by a local cell width."""
    if _axes(grid) != _axes(other):
        raise ValueError("Both grids must use the same axis order.")
    for expected, actual in zip(edges, _grid_edges(other), strict=True):
        width = min(np.diff(expected).min(), np.diff(actual).min())
        if not _same_positions(expected, actual, width):
            raise ValueError("Both grids must have the same physical cell boundaries.")


def check_group_grid(groups: Mapping[str, Any], grid: Mapping[str, Any]) -> None:
    """Verify the ordered physical cells shared by a grid grouping and another field.

    Raise ValueError on missing group geometry, periodic grids, a reordered axis
    or displaced edges. The two fields may measure different quantities.

    Examples
    --------
    Validate a one-cell grid before using its group mask.

    >>> import numpy as np
    >>> from pynbodyext.kernels.surfaces import check_group_grid, grid_clumps
    >>> grid = {"axes": tuple("xyz"), "edges": ([0, 1],) * 3, "density": np.ones((1, 1, 1))}
    >>> check_group_grid(grid_clumps(grid, [1]), grid)
    """
    if "grid_axes" not in groups or "grid_edges" not in groups:
        raise ValueError("Missing grid geometry. Recompute GridClumps on the original grid.")
    geometry = {"axes": groups["grid_axes"], "edges": groups["grid_edges"]}
    _check_grid_alignment(geometry, _grid_edges(geometry), grid)


def _geometry(grid: Mapping[str, Any], field: str) -> tuple[tuple[np.ndarray, ...], np.ndarray, Any, float]:
    edges = _grid_edges(grid)
    data = grid[field]
    source = array_unit_source(data)
    raw = np.asarray(source)
    if raw.shape != tuple(len(e) - 1 for e in edges) or raw.dtype.kind not in "iuf":
        raise ValueError("Expected a real scalar field matching three grid axes.")
    values = np.asarray(raw, dtype=float)
    if np.ma.isMaskedArray(data):
        values = np.where(np.ma.getmaskarray(data), np.nan, values)
    if not units.has_unit(source):
        return edges, values, units.Unit("1"), 1.0
    unit = physical_unit(source.units)
    scale = quantity_scale(source, unit)
    return edges, scaled_values(values, scale), unit, scale


def freeze_grid_cut(value: Any) -> Any:
    """Resolve grid cut arrays at their own epoch before signing or comparing.

    Return an independent, read-only array for each numeric array. Preserve
    physical units and convert sequences to tuples. Bare numbers retain the
    implicit field scale until comparison.

    Examples
    --------
    A detached level retains its value when the original array is edited.

    >>> import numpy as np
    >>> from pynbodyext.kernels.surfaces import freeze_grid_cut
    >>> value = np.array(2.0)
    >>> level = freeze_grid_cut(value)
    >>> value[...] = 3.0
    >>> assert float(level) == 2.0 and not level.flags.writeable
    """
    if isinstance(value, (list, tuple)):
        return tuple(freeze_grid_cut(v) for v in value)
    if not isinstance(value, np.ndarray):
        return value
    source = required_array(value, "Grid threshold")
    if np.asarray(source).dtype.kind not in "iuf":
        raise ValueError("Grid thresholds must be real.")
    if units.has_unit(source):
        unit = physical_unit(source.units)
        cut = SimArray(quantity_values(source, unit).astype(float, copy=True), unit)
    else:
        cut = np.array(source, dtype=float, copy=True)
    cut.flags.writeable = False
    return cut


def _cut(value: Any, unit: Any, scale: float, name: str) -> float:
    if isinstance(value, str) or units.is_unit(value) or units.has_unit(value):
        return _scalar(value, unit, name)
    return _scalar(value, None, name) * scale


def _thresholds(thresholds: Any, unit: Any, scale: float) -> np.ndarray:
    cuts = freeze_grid_cut(thresholds)
    if units.has_unit(cuts):
        return _boundaries(quantity_values(cuts, unit), "thresholds")
    return _boundaries([_cut(v, unit, scale, "threshold") for v in cuts], "thresholds")


@dataclass(frozen=True, slots=True, eq=False)
class ClumpTree:
    """One-based global group IDs for particle or grid hierarchies.

    Attributes
    ----------
    roots : tuple of int
        Global IDs with no parent.
    leaves : tuple of int
        Global IDs with no children.

    See Also
    --------
    clump_tree : Build this index from measured particle or grid groups.

    Notes
    -----
    Use clump_tree to index labels once. The children method returns immediate
    descendants. The ancestors method lists parents starting from the nearest, and
    mask selects members at that group level in the original particle or grid
    order. Group zero denotes unassigned members and is not a queryable group.

    Examples
    --------
    Use a uniform 2 x 2 x 2 xyz grid with unit-kpc cells spanning [0, 2] per axis.
    The density is 1 Msol/kpc³ everywhere.

    >>> from pynbodyext.properties import ClumpTree, clump_tree, grid_clumps
    >>> groups = grid_clumps(grid, [0.5, 1])
    >>> tree = clump_tree(groups)
    >>> assert tree.roots == (1,) and tree.children(1) == (2,)
    >>> assert isinstance(tree, ClumpTree)
    >>> assert tree.ancestors(2) == (1,)
    >>> assert tree.mask(2).sum() == 8
    """

    roots: tuple[int, ...]
    leaves: tuple[int, ...]
    _parent: tuple[int, ...]
    _children: tuple[tuple[int, ...], ...]
    _labels: np.ndarray
    _level: np.ndarray

    def _index(self, group: int) -> int:
        check_integer(group, "group")
        if group > len(self._parent):
            raise ValueError("Unknown group.")
        return group - 1

    def children(self, group: int) -> tuple[int, ...]:
        """Immediate children in ascending order.

        Notes
        -----
        Group IDs are positive. Children are one hierarchy step below the
        parent. A leaf returns an empty tuple. Zero denotes unassigned cells.

        Examples
        --------
        Given a ClumpTree containing group 1.

        >>> children = tree.children(1)
        >>> assert all(tree.ancestors(g)[0] == 1 for g in children)
        """
        return self._children[self._index(group)]

    def ancestors(self, group: int) -> tuple[int, ...]:
        """Parents from nearest to root, excluding the queried group.

        Notes
        -----
        Follow each positive parent ID until reaching a root. A root has no
        ancestors. Zero denotes unassigned members and cannot be queried.

        Examples
        --------
        Given a ClumpTree where group 2 is an immediate child of root 1.

        >>> assert tree.ancestors(2) == (1,)
        >>> assert tree.ancestors(1) == ()
        """
        result = []
        while group := self._parent[self._index(group)]:
            result.append(group)
        return tuple(result)

    def mask(self, group: int) -> np.ndarray:
        """Select the group's members in original particle or grid order.

        Notes
        -----
        Compare labels at this group's own threshold to its positive ID.
        The boolean array retains the input shape. For an extensive quantity,
        sum aligned values over True elements only once across nested levels.

        Examples
        --------
        Given a ClumpTree containing group 1 and aligned cell masses.

        >>> selected = tree.mask(1)
        >>> assert selected.shape == mass.shape
        >>> group_mass = mass[selected].sum()
        """
        return self._labels[self._level[self._index(group)]] == group


def clump_tree(result: Mapping[str, Any]) -> ClumpTree:
    """Index an existing ParticleClumps or GridClumps result without regrouping.

    Parameters
    ----------
    result : mapping
        Measured group labels and parent relationships.

    Returns
    -------
    ClumpTree
        Roots, leaves and indexed access to group relationships.

    See Also
    --------
    grid_clumps : Segment grid data before indexing.

    Notes
    -----
    Use one-based global group IDs across levels. A single child can represent the
    same membership at a higher threshold. The index owns a snapshot of
    levels and labels. Editing the input cannot change later mask queries.

    Examples
    --------
    Use a uniform 2 x 2 x 2 xyz grid with unit-kpc cells spanning [0, 2] per axis.
    The density is 1 Msol/kpc³ everywhere.

    >>> from pynbodyext.properties import clump_tree, grid_clumps
    >>> groups = grid_clumps(grid, [0.5, 1])
    >>> tree = clump_tree(groups)
    >>> assert tree.roots == (1,) and tree.children(1) == (2,)
    """
    return _clump_index(result, snapshot=True)


def _clump_index(result: Mapping[str, Any], *, snapshot: bool) -> ClumpTree:
    """Borrow membership only for the duration of an internal catalogue measurement."""
    keys, levels, labels = (np.asarray(required_array(result[key], key)) for key in ("parent", "level", "labels"))
    if (
        any(array.dtype.kind not in "iu" for array in (keys, levels, labels))
        or keys.ndim != 1
        or levels.shape != keys.shape
        or labels.ndim < 2
    ):
        raise ValueError("Expected integer parents, levels and labels.")
    if np.any(levels < 0) or np.any(levels >= len(labels)) or np.any(labels < 0) or np.any(labels > len(keys)):
        raise ValueError("Invalid clump level or label.")
    children: list[list[int]] = [[] for _ in keys]
    roots = []
    for group, parent in enumerate(keys, 1):
        if (
            not 0 <= parent < group
            or (not parent and levels[group - 1] != 0)
            or (parent and levels[parent - 1] + 1 != levels[group - 1])
        ):
            raise ValueError("Parents must precede children at the previous level.")
        if parent:
            children[parent - 1].append(group)
        else:
            roots.append(group)
    if snapshot:
        labels, levels = labels.copy(), levels.copy()
        labels.flags.writeable = levels.flags.writeable = False
    return ClumpTree(
        tuple(roots),
        tuple(i for i, kids in enumerate(children, 1) if not kids),
        tuple(map(int, keys)),
        tuple(map(tuple, children)),
        labels,
        levels,
    )


def grid_clumps(
    grid: Mapping[str, Any], thresholds: Any, *, field: str = "density", min_cells: int = 1, connectivity: int = 6
) -> dict[str, Any]:
    """Label 3D superlevel components with face, edge or corner connectivity.

    Parameters
    ----------
    grid : mapping
        Three-dimensional scalar fields and physical cell edges.
    thresholds : array-like
        Strictly increasing inclusive cutoffs in field units.
    field : str, default "density"
        Scalar grid field used for grouping.
    min_cells : int, default 1
        Smallest retained component size.
    connectivity : {6, 18, 26}, default 6
        Link faces, also edges, or also corners.

    Returns
    -------
    dict
        Labels per level, counts, volumes in cubic kpc, parent IDs and leaf flags.
        grid_axes lists the three axis names in storage order. grid_edges contains
        one kpc vector of length n + 1 for each axis with n cells.

    See Also
    --------
    clump_tree : Navigate the hierarchy without repeating the segmentation.

    Notes
    -----
    Thresholds are increasing and inclusive. Volumes sum occupied cells
    using the actual edges. Nodes at distinct levels may share members.
    The returned grid_axes and grid_edges identify the cells in storage order.
    Bare thresholds use the field scale. Explicit quantities use their own
    physical calibration. Returned thresholds are in physical field units.

    Examples
    --------
    Use a uniform 2 x 2 x 2 xyz grid with unit-kpc cells spanning [0, 2] per axis.
    The density is 1 Msol/kpc³ in all cells.

    >>> import numpy as np
    >>> from pynbodyext.properties import grid_clumps
    >>> groups = grid_clumps(grid, [0.5])
    >>> np.testing.assert_allclose(groups["volume"].in_units("kpc^3"), [8])
    """
    edges, data, unit, scale = _geometry(grid, field)
    check_integer(min_cells, "min_cells")
    if connectivity not in (6, 18, 26):
        raise ValueError("connectivity must be 6, 18 or 26.")
    cuts = _thresholds(thresholds, unit, scale)
    if not len(cuts):
        raise ValueError("Supply at least one threshold.")
    structure = ndimage.generate_binary_structure(3, (6, 18, 26).index(connectivity) + 1)
    volume = np.einsum("i,j,k->ijk", *(np.diff(e) for e in edges))
    labels = np.zeros((len(cuts), *data.shape), dtype=np.intp)
    parents: list[int] = []
    counts: list[int] = []
    volumes: list[float] = []
    levels: list[int] = []
    for level, limit in enumerate(cuts):
        raw, n = ndimage.label(np.isfinite(data) & (data >= limit), structure)
        count = np.bincount(raw.ravel(), minlength=n + 1)
        keep = count >= min_cells
        keep[0] = False
        if not keep.any():
            break
        mapping = np.where(keep, len(parents) + np.cumsum(keep), 0)
        labels[level] = mapping[raw]
        ancestors = np.zeros(n + 1, dtype=np.intp)
        if level:
            # All cells of a connected subset have the same previous parent.
            ancestors[raw] = labels[level - 1]
        parents.extend(ancestors[keep])
        counts.extend(count[keep])
        levels.extend([level] * int(keep.sum()))
        volumes.extend(np.bincount(raw.ravel(), weights=volume.ravel(), minlength=n + 1)[keep])
    parent = np.array(parents, dtype=np.intp)
    return {
        "labels": labels,
        "grid_axes": _axes(grid),
        "grid_edges": tuple(SimArray(e.copy(), "kpc") for e in edges),
        "thresholds": SimArray(cuts, unit),
        "count": np.asarray(counts, dtype=np.intp),
        "volume": SimArray(volumes, "kpc^3"),
        "level": np.asarray(levels, dtype=np.intp),
        "parent": parent,
        "is_leaf": np.bincount(parent, minlength=len(parent) + 1)[1:] == 0,
    }


def triangular_surface(vertices: Any, faces: Any) -> dict[str, Any]:
    """Build surface geometry from physical xyz positions and oriented index triples.

    Parameters
    ----------
    vertices : array-like
        Physical xyz coordinates of shape (N, 3), bare in kpc.
    faces : integer array
        Ordered zero-based vertex indices of shape (F, 3).

    Returns
    -------
    dict
        Vertices, faces, oriented normals, face_area and total area in kpc².

    See Also
    --------
    surface_mass_flux : Integrate gas crossing rates on these faces.

    Notes
    -----
    Bare lengths use kpc. The right hand rule fixes the positive direction.

    Each oriented area vector is half the cross product of the two edges from the
    first vertex. Reversing a face reverses its flux sign. The returned
    mesh owns its coordinates and indices. Rebuild it after editing geometry.

    Examples
    --------
    A triangle in the xy plane with legs 2 and 1 kpc has area 1 kpc².

    >>> import numpy as np
    >>> from pynbodyext.properties import triangular_surface
    >>> mesh = triangular_surface([[0, 0, 0], [2, 0, 0], [0, 1, 0]], [[0, 1, 2]])
    >>> np.testing.assert_allclose(mesh["area"], 1)
    >>> np.testing.assert_allclose(mesh["normals"], [[0, 0, 1]])
    """
    xyz = _lengths(vertices).copy()
    indices = np.array(required_array(faces, "Face indices"), copy=True)
    if (
        xyz.ndim != 2
        or xyz.shape[1] != 3
        or indices.ndim != 2
        or indices.shape[1] != 3
        or indices.dtype.kind not in "iu"
    ):
        raise ValueError("Expected (N,3) positions and (M,3) integer indices.")
    if np.any(indices < 0) or np.any(indices >= len(xyz)):
        raise ValueError("Face indices outside the vertex array.")
    triangles = xyz[indices]
    cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    lengths = np.linalg.norm(cross, axis=1)
    if np.any(lengths <= 0) or not np.isfinite(lengths).all():
        raise ValueError("Triangular faces must have finite positive area.")
    return {
        "vertices": SimArray(xyz, "kpc"),
        "faces": indices,
        "centroids": SimArray(triangles.mean(axis=1), "kpc"),
        "normals": cross / lengths[:, None],
        "face_area": SimArray(lengths / 2, "kpc^2"),
        "area": SimArray(lengths.sum() / 2, "kpc^2"),
    }


def checked_surface(surface: Mapping[str, Any]) -> dict[str, Any]:
    """Rebuild a surface from vertices and faces, checking any derived columns.

    Return the same independent geometry as triangular_surface. Reject missing
    vertex coordinates and inconsistent normals, centroids or areas.

    Examples
    --------
    Rebuild the geometry of one triangle in the xy plane.

    >>> from pynbodyext.kernels.surfaces import checked_surface
    >>> surface = checked_surface({"vertices": [[0, 0, 0], [2, 0, 0], [0, 1, 0]], "faces": [[0, 1, 2]]})
    >>> assert float(surface["area"].in_units("kpc^2")) == 1.0
    """
    if "vertices" not in surface or "faces" not in surface:
        raise ValueError("A surface requires vertices and oriented faces.")
    mesh = triangular_surface(surface["vertices"], surface["faces"])
    for key, target in (("normals", "1"), ("centroids", "kpc"), ("face_area", "kpc^2"), ("area", "kpc^2")):
        if key not in surface:
            continue
        column = required_array(surface[key], key)
        expected = np.asarray(mesh[key])
        values = np.asarray(column)
        if values.shape != expected.shape or values.dtype.kind not in "iuf":
            raise ValueError(f"Invalid surface geometry for {key}.")
        if units.has_unit(column):
            values = quantity_values(column, target)
        if key == "centroids":
            matches = _same_positions(expected, values, np.sqrt(np.asarray(mesh["face_area"]))[:, None])
        else:
            matches = np.allclose(values, expected, rtol=1e-12, atol=0)
        if not matches:
            raise ValueError(f"Inconsistent surface geometry for {key}. Rebuild from vertices and faces.")
    return mesh


def surface_orientation(mesh: Mapping[str, Any]) -> tuple[bool, bool, float | None]:
    """Measure closure and winding on a mesh returned by triangular_surface.

    Return edge closure, outward orientation on every shell and signed volume
    in kpc³. An open or empty surface has no volume. Use checked_surface first
    on externally supplied geometry.

    Examples
    --------
    A single triangular patch does not enclose a volume.

    >>> from pynbodyext.kernels.surfaces import surface_orientation, triangular_surface
    >>> mesh = triangular_surface([[0, 0, 0], [2, 0, 0], [0, 1, 0]], [[0, 1, 2]])
    >>> assert surface_orientation(mesh) == (False, False, None)
    """
    faces = np.asarray(mesh["faces"])
    if not len(faces):
        return False, False, None
    edges = np.stack((faces.ravel(), np.roll(faces, -1, axis=1).ravel()), axis=1)
    forward = np.lexsort((edges[:, 1], edges[:, 0]))
    backward = np.lexsort((edges[:, 0], edges[:, 1]))
    ordered = edges[forward]
    if not np.array_equal(ordered, edges[backward, ::-1]) or np.any(np.all(ordered[1:] == ordered[:-1], axis=1)):
        return False, False, None

    # Each edge is emitted by its face in order. Pairing it with the
    # reverse edge also supplies the adjacency graph without a second sort.
    graph = coo_matrix((np.ones(len(edges), dtype=bool), (forward // 3, backward // 3)), shape=(len(faces), len(faces)))
    count, labels = connected_components(graph, directed=False)
    anchors = np.full(count, len(faces))
    np.minimum.at(anchors, labels, np.arange(len(faces)))
    # Any point on a face has the same normal projection. Use a local
    # vertex per component to avoid subtracting rounded distant centroids.
    points = np.asarray(mesh["vertices"])[faces[:, 0]]
    offsets = points - points[anchors[labels]]
    triple_volume = np.einsum("ij,ij->i", offsets, mesh["normals"]) * np.asarray(mesh["face_area"])
    signed = np.bincount(labels, weights=triple_volume) / 3
    return True, bool(np.all(np.isfinite(signed) & (signed > 0))), float(signed.sum())


def _active_cells(data: np.ndarray, level: float) -> np.ndarray:
    # Count high corners in place. Skip cubes touching masked samples.
    shape = tuple(n - 1 for n in data.shape)
    counts = np.zeros(shape, dtype=np.int8)
    valid = np.ones(shape, dtype=bool)
    for corner in product((0, 1), repeat=3):
        samples = data[tuple(slice(i, i + n) for i, n in zip(corner, shape, strict=True))]
        counts += samples >= level
        valid &= np.isfinite(samples)
    return np.flatnonzero(valid & (counts > 0) & (counts < 8))


def _intersections(
    ids: np.ndarray, field: np.ndarray, coords: np.ndarray, level: float
) -> tuple[np.ndarray, np.ndarray]:
    """Walk six face-compatible tetrahedra per active cube.

    Each cut is a triangle or a quadrilateral. Shared edges use the same
    ordered pair of sample IDs, including exact crossings on grid vertices.
    """
    high = field[ids] >= level
    order = np.argsort(high, axis=1, kind="stable")
    sorted_ids = np.take_along_axis(ids, order, axis=1)
    faces = []
    directions = []
    for nlow in (1, 2, 3):
        cells = sorted_ids[high.sum(axis=1) == 4 - nlow]
        if not len(cells):
            continue
        low, upper = cells[:, :nlow], cells[:, nlow:]
        # Sorted endpoints around a quadrilateral give a consistent diagonal.
        sides = [(0, 0), (0, 1), (1, 1), (1, 0)] if nlow == 2 else list(product(range(nlow), range(4 - nlow)))
        edge = np.stack([np.stack([low[:, i], upper[:, j]], axis=1) for i, j in sides], axis=1)
        edge[:, :, 0] = np.where(field[edge[:, :, 1]] == level, edge[:, :, 1], edge[:, :, 0])
        normal_hint = coords[low[:, 0]] - coords[upper[:, 0]]
        for triangle in ((0, 1, 2), (0, 2, 3)) if nlow == 2 else ((0, 1, 2),):
            faces.append(edge[:, triangle, :])
            directions.append(normal_hint)
    return np.concatenate(faces), np.concatenate(directions)


def _mesh(data: np.ndarray, level: float, centers: tuple[np.ndarray, ...]) -> tuple[np.ndarray, np.ndarray]:
    active = _active_cells(data, level)
    if not active.size:
        return np.empty((0, 3)), np.empty((0, 3), dtype=np.intp)
    base = np.unravel_index(active, tuple(n - 1 for n in data.shape))
    anchor = np.ravel_multi_index(base, data.shape)
    strides = np.array([data.shape[1] * data.shape[2], data.shape[2], 1])
    corners = np.array(list(product((0, 1), repeat=3))) @ strides
    # Only materialize coordinates for cells that touch the contour.
    selected, inverse = np.unique((anchor[:, None] + corners).ravel(), return_inverse=True)
    local = inverse.reshape(-1, 8)
    ijk = np.unravel_index(selected, data.shape)
    coords = np.column_stack([c[index] for c, index in zip(centers, ijk, strict=True)])
    field = data.ravel()[selected]
    blocks = []
    hints = []
    for a, b, c in permutations((1, 2, 4)):
        ids = local[:, [0, a, a + b, a + b + c]]
        high = field[ids] >= level
        cut = high.any(axis=1) & ~high.all(axis=1)
        if cut.any():
            pairs, normal = _intersections(ids[cut], field, coords, level)
            blocks.append(pairs)
            hints.append(normal)
    edge, index = np.unique(np.concatenate(blocks).reshape(-1, 2), axis=0, return_inverse=True)
    first, last = edge.T
    lo, hi = field[first], field[last]
    f = np.divide(level - lo, hi - lo, out=np.zeros_like(hi), where=hi != lo)
    vertices = coords[first] + f[:, None] * (coords[last] - coords[first])
    faces = index.reshape(-1, 3)
    v = vertices[faces]
    normal = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    sign = np.einsum("ij,ij->i", normal, np.concatenate(hints))
    faces[sign < 0] = faces[sign < 0, ::-1]
    faces = faces[sign != 0]
    # On a zero-thickness ridge two adjacent tetrahedra contribute the
    # same facet with opposite normals. Neither bounds a finite volume.
    _, unique, counts = np.unique(np.sort(faces, axis=1), axis=0, return_index=True, return_counts=True)
    used, new = np.unique(faces[np.sort(unique[counts == 1])].ravel(), return_inverse=True)
    return vertices[used], new.reshape(-1, 3)


def iso_surface(
    grid: Mapping[str, Any], level: Any, *, field: str = "density", outward: str = "decreasing"
) -> dict[str, Any]:
    """Triangulate a scalar level using linear interpolation in tetrahedra.

    Parameters
    ----------
    grid : mapping
        Physical Cartesian grid with scalar samples at cell centres.
    level : scalar
        Isovalue in field units.
    field : str, default "density"
        Grid scalar from which to construct the surface.
    outward : {"decreasing", "increasing"}
        Orient normals toward lower (default) or higher field values.

    Returns
    -------
    dict
        Vertices and centroids in kpc, triangular faces, oriented unit normals,
        face_area and total area in kpc².

    See Also
    --------
    surface_mass_flux : Integrate crossing rates on the reconstructed mesh.

    Notes
    -----
    Samples are at cell centres. There is no extrapolation to outer edges
    or across missing data. Equality belongs to the high side. Normals point
    toward decreasing field by default, outward from dense regions.
    Opposing facets on a zero-thickness ridge cancel.

    Examples
    --------
    Use box_bins with xyz edges [0, 1, 2] kpc per axis. The snapshot layer has one
    particle at each cell centre, 3 Msol at x = 0.5 and 1 Msol at x = 1.5 kpc. All
    velocities are 10 km/s along +x.

    >>> import numpy as np
    >>> from pynbodyext.properties import iso_surface, ParticleDeposit
    >>> mass = ParticleDeposit(box_bins)
    >>> mesh = iso_surface(mass(layer), 2)
    >>> np.testing.assert_allclose(mesh["area"].in_units("kpc^2"), 1)
    >>> np.testing.assert_allclose(mesh["normals"][:, 0], 1)
    """
    edges, values, unit, scale = _geometry(grid, field)
    if outward not in ("decreasing", "increasing"):
        raise ValueError("Choose decreasing or increasing for outward.")
    axes = _axes(grid)
    order = tuple(axes.index(axis) for axis in _XYZ)
    centers = tuple((edges[i][1:] + edges[i][:-1]) / 2 for i in order)
    vertices, faces = _mesh(values.transpose(order), _cut(freeze_grid_cut(level), unit, scale, "level"), centers)
    return triangular_surface(vertices, faces if outward == "decreasing" else faces[:, ::-1])


def face_samples(
    data: Any,
    key: str,
    centers: SimArray,
    tail: tuple[int, ...],
    unit: Any = None,
    *,
    rows: slice | None = None,
    resolve_epoch: bool = False,
    nonnegative: bool = False,
) -> SimArray:
    """Sample a grid or broadcast a constant in physical xyz component order."""
    is_grid = isinstance(data, Mapping)
    context: dict[str, float] = {}
    source = array_unit_context(data.get(key) if is_grid else data, context)
    if is_grid:
        axes = _spatial_axes(data)
        if nonnegative and np.any(np.asanyarray(data[key]) < 0):
            raise ValueError(f"{key} grid must be nonnegative.")
        points = centers[:, [_XYZ.index(a) for a in axes]]
        data = sample_grid(data, points, field=key)
    elif rows is not None:
        # A slice can drop units attached directly to a masked array.
        data = data[rows]
    if not units.has_unit(source):
        raise ValueError(f"Supply physical units for {key}.")
    if np.asarray(data).dtype.kind not in "iuf":
        raise ValueError(f"Expected real {key} values.")
    values = np.asarray(data, dtype=float)
    if np.ma.isMaskedArray(data):
        values = np.where(np.ma.getmaskarray(data), np.nan, values)
    shape = (len(centers), *tail)
    if not is_grid and values.shape == tail:
        values = np.broadcast_to(values, shape)
    if values.shape != shape:
        raise ValueError(f"Expected {key} values with shape {shape} or {tail}.")
    target = unit if unit is not None else source.units
    if resolve_epoch:
        target = physical_unit(target)
    samples = scaled_values(values, source.units.ratio(target, **context))
    if nonnegative and np.any(samples < 0):
        raise ValueError(f"{key} must be nonnegative.")
    if not is_grid and samples is values:
        samples = samples.copy()
    return SimArray(samples, target)


def _sample(data: Any, key: str, centers: SimArray, unit: str, tail: tuple[int, ...]) -> np.ndarray:
    values = np.asarray(face_samples(data, key, centers, tail, unit, nonnegative=not tail))
    if not np.isfinite(values).all():
        raise ValueError(f"Provide finite {key} values at every face centroid.")
    return values


def _signed_flux(flux: np.ndarray, unit: Any, direction: np.ndarray, valid: np.ndarray) -> dict[str, SimArray]:
    """Group scalar or vector contributions by crossing sign, optionally in rows of faces."""

    def total(use: np.ndarray) -> SimArray:
        include = valid & use
        if valid.ndim == 1:
            if len(valid) and not valid.any():
                return SimArray(np.full(flux.shape[1:], np.nan), unit)
            return SimArray(flux[include].sum(axis=0), unit)
        if flux.ndim > valid.ndim:
            include = include[..., None]
        summed = np.where(include, flux, 0.0).sum(axis=1)
        if valid.shape[1]:
            summed[~valid.any(axis=1)] = np.nan
        return SimArray(summed, unit)

    return {
        "face_flux": SimArray(flux, unit),
        "outflow": total(direction > 0),
        "inflow": total(direction < 0),
        "net": total(valid),
    }


def surface_volume_flux(
    surface: Mapping[str, Any],
    velocity: Any,
    *,
    velocity_field: str = "values",
) -> dict[str, SimArray]:
    """Integrate signed volume flux at triangle centroids.

    Parameters
    ----------
    surface : mapping
        Oriented mesh from triangular_surface or iso_surface.
    velocity : array-like or mapping
        Velocity with physical xyz components in km/s.
    velocity_field : str, default "values"
        Velocity key for a grid input.

    Returns
    -------
    dict
        Signed face flux, inflow, outflow and net volume per time in kpc³/yr,
        with the normal velocity in kpc/yr.

    See Also
    --------
    surface_mass_flux : Integrate transport weighted by mass density.

    Notes
    -----
    Supply a constant SimArray, one value per face or a deposited grid.
    The area vector points outwards. Inflow is signed negative.

    Examples
    --------
    The triangle has area 1 kpc² and normal +z.

    >>> import numpy as np
    >>> from pynbodyext.properties import surface_volume_flux, triangular_surface
    >>> from pynbody.array import SimArray
    >>> mesh = triangular_surface([[0, 0, 0], [2, 0, 0], [0, 1, 0]], [[0, 1, 2]])
    >>> v = SimArray([[0.0, 0.0, 2.0]], "km s^-1")
    >>> result = surface_volume_flux(mesh, v)
    >>> np.testing.assert_allclose(result["net"].in_units("km s^-1 kpc^2"), 2)
    """
    flux, vn, _ = _volume_flow(surface, velocity, velocity_field)
    return _flux_totals(flux, vn, "kpc^3 yr^-1")


def surface_mass_flux(
    surface: Mapping[str, Any],
    velocity: Any,
    *,
    density: Any,
    velocity_field: str = "values",
    density_field: str = "density",
) -> dict[str, SimArray]:
    """Integrate signed mass flux using an explicit density at each triangle centroid.

    Parameters
    ----------
    surface : mapping
        Oriented mesh from triangular_surface or iso_surface.
    velocity : array-like or mapping
        Velocity with physical xyz components in km/s.
    density : array-like or mapping
        Mass density in Msol/kpc³, including a species mass density if desired.
    velocity_field : str, default "values"
        Velocity key for a grid input.
    density_field : str, default "density"
        Density key for a grid input.

    Returns
    -------
    dict
        Signed face flux, inflow, outflow and net mass per time in Msol/yr,
        with the normal velocity in kpc/yr.

    See Also
    --------
    surface_volume_flux : Measure volume transport without density.

    Notes
    -----
    Supply a constant SimArray, one value per face or a deposited grid.
    Every unmasked density in a supplied grid must be nonnegative before
    interpolation, including cells outside the sampled triangles. Zero is valid.

    Examples
    --------
    The triangle has area 1 kpc² and normal +z.

    >>> import numpy as np
    >>> from pynbodyext.properties import surface_mass_flux, triangular_surface
    >>> from pynbody.array import SimArray
    >>> mesh = triangular_surface([[0, 0, 0], [2, 0, 0], [0, 1, 0]], [[0, 1, 2]])
    >>> v = SimArray([0.0, 0.0, 2.0], "kpc Gyr^-1")
    >>> result = surface_mass_flux(mesh, v, density=SimArray([3.0], "Msol kpc^-3"))
    >>> np.testing.assert_allclose(result["net"].in_units("Msol Gyr^-1"), 6)
    """
    if density is None:
        raise ValueError("mass flux requires a density value")
    flux, vn, centers = _volume_flow(surface, velocity, velocity_field)
    flux *= _sample(density, density_field, centers, "Msol kpc^-3", ())
    return _flux_totals(flux, vn, "Msol yr^-1")


def _volume_flow(
    surface: Mapping[str, Any], velocity: Any, velocity_field: str
) -> tuple[np.ndarray, np.ndarray, SimArray]:
    surface = checked_surface(surface)
    centers = surface["centroids"]
    speed = _sample(velocity, velocity_field, centers, "kpc yr^-1", (3,))
    vn = np.einsum("ij,ij->i", speed, surface["normals"])
    return vn * np.asarray(surface["face_area"].in_units("kpc^2")), vn, centers


def _flux_totals(flux: np.ndarray, vn: np.ndarray, unit: str) -> dict[str, SimArray]:
    return {
        **_signed_flux(flux, unit, vn, np.ones(len(flux), dtype=bool)),
        "normal_velocity": SimArray(vn, "kpc yr^-1"),
    }
