"""Threshold hierarchies, oriented triangular surfaces and transport across them."""

from collections.abc import Mapping
from dataclasses import dataclass
from itertools import permutations, product
from typing import Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray
from scipy import ndimage

from pynbodyext.calculate import PostprocessorBase
from pynbodyext.calculate.nodes._sequences import freeze_axis
from pynbodyext.properties.fields import _lengths, sample_grid
from pynbodyext.util._integers import check_integer
from pynbodyext.util.arrays import increasing_edges as _boundaries, scalar_in_units as _scalar
from pynbodyext.util.rays import _axes

__all__ = [
    "ClumpTree",
    "clump_tree",
    "GridClumps",
    "grid_clumps",
    "IsoSurface",
    "iso_surface",
    "triangular_surface",
    "SurfaceFlux",
    "surface_flux",
]

_XYZ = ("x", "y", "z")


def _geometry(grid: Mapping[str, Any], field: str) -> tuple[tuple[np.ndarray, ...], np.ndarray, Any]:
    _axes(grid)
    if grid.get("periodic", False):
        raise ValueError("Unwrap a periodic grid and supply the desired finite region first.")
    edges = tuple(_boundaries(_lengths(v), "grid edges") for v in grid["edges"])
    data = grid[field]
    if len(edges) != 3 or any(len(e) < 2 for e in edges) or np.shape(data) != tuple(len(e) - 1 for e in edges):
        raise ValueError("Expected a scalar field matching three edge arrays.")
    if np.asarray(data).dtype.kind not in "iuf":
        raise ValueError("The grid field must be real.")
    values = np.asarray(data, dtype=float)
    if np.ma.isMaskedArray(data):
        values = np.where(np.ma.getmaskarray(data), np.nan, values)
    return edges, values, data.units if units.has_unit(data) else units.Unit("1")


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
    same membership at a higher threshold.

    Examples
    --------
    Use a uniform 2 x 2 x 2 xyz grid with unit-kpc cells spanning [0, 2] per axis.
    The density is 1 Msol/kpc³ everywhere.

    >>> from pynbodyext.properties import clump_tree, grid_clumps
    >>> groups = grid_clumps(grid, [0.5, 1])
    >>> tree = clump_tree(groups)
    >>> assert tree.roots == (1,) and tree.children(1) == (2,)
    """
    keys, levels, labels = (np.asarray(result[key]) for key in ("parent", "level", "labels"))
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

    See Also
    --------
    clump_tree : Navigate the hierarchy without repeating the segmentation.

    Notes
    -----
    Thresholds are increasing and inclusive. Volumes sum occupied cells
    using the actual edges. Nodes at distinct levels may share members.

    Examples
    --------
    Use a uniform 2 x 2 x 2 xyz grid with unit-kpc cells spanning [0, 2] per axis.
    The density is 1 Msol/kpc³ in all cells.

    >>> import numpy as np
    >>> from pynbodyext.properties import grid_clumps
    >>> groups = grid_clumps(grid, [0.5])
    >>> np.testing.assert_allclose(groups["volume"].in_units("kpc^3"), [8])
    """
    edges, data, unit = _geometry(grid, field)
    check_integer(min_cells, "min_cells")
    if connectivity not in (6, 18, 26):
        raise ValueError("connectivity must be 6, 18 or 26.")
    cuts = _boundaries(
        [_scalar(v, unit, "threshold") for v in thresholds]
        if not units.has_unit(thresholds)
        else thresholds.in_units(unit),
        "thresholds",
    )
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
        "thresholds": SimArray(cuts, unit),
        "count": np.asarray(counts, dtype=np.intp),
        "volume": SimArray(volumes, "kpc^3"),
        "level": np.asarray(levels, dtype=np.intp),
        "parent": parent,
        "is_leaf": np.bincount(parent, minlength=len(parent) + 1)[1:] == 0,
    }


@PostprocessorBase.dataclass
class GridClumps(PostprocessorBase[dict[str, Any]]):
    """Find linked superlevel regions in a deposited three-dimensional field.

    Parameters
    ----------
    thresholds : array-like
        Strictly increasing inclusive cutoffs in field units.
    field : str, default "density"
        Scalar grid field used for grouping.
    min_cells : int, default 1
        Smallest retained component size.
    connectivity : {6, 18, 26}, default 6
        Link faces, also edges, or also corners.
    source : calculator
        Deposited scalar field on a three-dimensional Cartesian grid.

    Returns
    -------
    dict
        .run(sim).value contains labels per level, counts, volumes in cubic kpc,
        parent IDs and leaf flags.

    See Also
    --------
    grid_clumps : Segment a detached field.

    Notes
    -----
    Label connected cells independently at each threshold. Group volumes can
    overlap across levels, so summing all levels double counts material.

    Examples
    --------
    Use two 1 Msol gas particles at (0.5, 0.5, 0.5) and (1.5, 0.5, 0.5) kpc.

    >>> import numpy as np
    >>> from pynbodyext.properties import GridClumps, ParticleDeposit
    >>> from pynbodyext.calculate import Bin1D
    >>> bins = Bin1D("x", edges=[0, 1, 2]) @ Bin1D("y", edges=[0, 1]) @ Bin1D("z", edges=[0, 1])
    >>> src = ParticleDeposit(bins, method="ngp")
    >>> groups = GridClumps([0.5], source=src)(gas)
    >>> np.testing.assert_array_equal(groups["count"], [2])
    """

    signature_name = "pynbodyext.properties.GridClumps"
    thresholds: Any
    field: str = "density"
    min_cells: int = 1
    connectivity: int = 6

    def __post_init__(self) -> None:
        freeze_axis(self, "thresholds")

    def process(self, value: Any) -> dict[str, Any]:
        """Label connected cells reaching each threshold in the selected three-dimensional grid field."""
        return grid_clumps(
            value, self.thresholds, field=self.field, min_cells=self.min_cells, connectivity=self.connectivity
        )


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
    surface_flux : Integrate gas crossing rates on these faces.

    Notes
    -----
    Bare lengths use kpc. The right hand rule fixes the positive direction.

    Each oriented area vector is half the cross product of the two edges from the
    first vertex. Reversing a face reverses its flux sign.

    Examples
    --------
    A triangle in the xy plane with legs 2 and 1 kpc has area 1 kpc².

    >>> import numpy as np
    >>> from pynbodyext.properties import triangular_surface
    >>> mesh = triangular_surface([[0, 0, 0], [2, 0, 0], [0, 1, 0]], [[0, 1, 2]])
    >>> np.testing.assert_allclose(mesh["area"], 1)
    >>> np.testing.assert_allclose(mesh["normals"], [[0, 0, 1]])
    """
    xyz = _lengths(vertices)
    indices = np.asarray(faces)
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
    surface_flux : Integrate crossing rates on the reconstructed mesh.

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
    edges, values, unit = _geometry(grid, field)
    if outward not in ("decreasing", "increasing"):
        raise ValueError("Choose decreasing or increasing for outward.")
    axes = _axes(grid)
    order = tuple(axes.index(axis) for axis in _XYZ)
    centers = tuple((edges[i][1:] + edges[i][:-1]) / 2 for i in order)
    vertices, faces = _mesh(values.transpose(order), _scalar(level, unit, "level"), centers)
    return triangular_surface(vertices, faces if outward == "decreasing" else faces[:, ::-1])


@PostprocessorBase.dataclass
class IsoSurface(PostprocessorBase[dict[str, Any]]):
    """Extract a triangular surface from an upstream Cartesian grid.

    Parameters
    ----------
    level : scalar
        Isovalue in field units.
    field : str, default "density"
        Grid scalar from which to construct the surface.
    outward : {"decreasing", "increasing"}
        Orient normals toward lower (default) or higher field values.
    source : calculator
        Upstream three-dimensional Cartesian grid.

    Returns
    -------
    dict
        .run(sim).value contains vertices and centroids in kpc, triangular faces,
        oriented unit normals, face_area and total area in kpc².

    See Also
    --------
    iso_surface : Extract the mesh from a measured grid.

    Notes
    -----
    Interpolate linearly within tetrahedra between cell centres. The planar cut in
    the example spans only the inner 1 kpc by 1 kpc between sample centres, with
    no extrapolation to the box boundary.

    Examples
    --------
    Use box_bins with xyz edges [0, 1, 2] kpc per axis. The snapshot layer has one
    particle at each cell centre, 3 Msol at x = 0.5 and 1 Msol at x = 1.5 kpc. All
    velocities are 10 km/s along +x.

    >>> import numpy as np
    >>> from pynbodyext.properties import IsoSurface, ParticleDeposit
    >>> mass = ParticleDeposit(box_bins)
    >>> mesh = IsoSurface(2, source=mass)(layer)
    >>> np.testing.assert_allclose(mesh["area"].in_units("kpc^2"), 1)
    >>> np.testing.assert_allclose(mesh["centroids"][:, 0], 1)
    """

    signature_name = "pynbodyext.properties.IsoSurface"
    level: Any
    field: str = "density"
    outward: str = "decreasing"

    def process(self, value: Any) -> dict[str, Any]:
        """Extract a triangular mesh at the selected field level and orient its face normals."""
        return iso_surface(value, self.level, field=self.field, outward=self.outward)


def _face_samples(data: Any, key: str, centers: SimArray, tail: tuple[int, ...], unit: Any = None) -> SimArray:
    """Sample a grid or broadcast a constant in physical xyz component order."""
    is_grid = isinstance(data, Mapping)
    if is_grid:
        axes = _axes(data)
        points = centers[:, [_XYZ.index(a) for a in axes]]
        data = sample_grid(data, points, field=key)
    if not units.has_unit(data):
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
    target = unit if unit is not None else data.units
    context = data.conversion_context() if hasattr(data, "conversion_context") else {}
    return SimArray(values * data.units.ratio(target, **context), target)


def _sample(data: Any, key: str, centers: SimArray, unit: str, tail: tuple[int, ...]) -> np.ndarray:
    values = np.asarray(_face_samples(data, key, centers, tail, unit))
    if not np.isfinite(values).all():
        raise ValueError(f"Provide finite {key} values at every face centroid.")
    return values


def _signed_flux(flux: np.ndarray, unit: Any, direction: np.ndarray, valid: np.ndarray) -> dict[str, SimArray]:
    """Group scalar or vector contributions by the sign of a scalar normal flow."""

    def total(use: np.ndarray) -> SimArray:
        if len(valid) and not valid.any():
            return SimArray(np.full(flux.shape[1:], np.nan), unit)
        return SimArray(flux[valid & use].sum(axis=0), unit)

    return {
        "face_flux": SimArray(flux, unit),
        "outflow": total(direction > 0),
        "inflow": total(direction < 0),
        "net": total(valid),
    }


def surface_flux(
    surface: Mapping[str, Any],
    velocity: Any,
    *,
    density: Any = None,
    velocity_field: str = "values",
    density_field: str = "density",
) -> dict[str, SimArray]:
    """Integrate signed volume or mass flux at triangle centroids.

    Parameters
    ----------
    surface : mapping
        Oriented mesh from triangular_surface or iso_surface.
    velocity : array-like or mapping
        Velocity with physical xyz components in km/s.
    density : array-like or mapping, optional
        Mass density in Msol/kpc³.
    velocity_field : str, default "values"
        Velocity key for a grid input.
    density_field : str, default "density"
        Density key for a grid input.

    Returns
    -------
    dict
        Signed face and total fluxes with inflow and outflow contributions.

    See Also
    --------
    surface_transport : Include moving boundaries and energy fluxes.

    Notes
    -----
    Velocity components use physical xyz order. Supply a constant SimArray,
    one value per face or a deposited grid for each input. A positive normal
    velocity gives outflow. Inflow is signed negative. Supplying a mass density
    (including a species mass density) gives Msol/yr instead of kpc³/yr.

    Examples
    --------
    The triangle has area 1 kpc² and normal +z. Give each face a vector in km/s.

    >>> import numpy as np
    >>> from pynbodyext.properties import surface_flux, triangular_surface
    >>> from pynbody.array import SimArray
    >>> mesh = triangular_surface([[0, 0, 0], [2, 0, 0], [0, 1, 0]], [[0, 1, 2]])
    >>> v = SimArray([[0.0, 0.0, 2.0]], "km s^-1")
    >>> result = surface_flux(mesh, v)
    >>> np.testing.assert_allclose(result["net"].in_units("km s^-1 kpc^2"), 2)
    """
    centers = surface["centroids"]
    speed = _sample(velocity, velocity_field, centers, "kpc yr^-1", (3,))
    vn = np.einsum("ij,ij->i", speed, surface["normals"])
    flux = vn * np.asarray(surface["face_area"].in_units("kpc^2"))
    unit = "kpc^3 yr^-1"
    if density is not None:
        rho = _sample(density, density_field, centers, "Msol kpc^-3", ())
        if np.any(rho < 0):
            raise ValueError("Density must be nonnegative.")
        flux *= rho
        unit = "Msol yr^-1"
    return {
        **_signed_flux(flux, unit, vn, np.ones(len(flux), dtype=bool)),
        "normal_velocity": SimArray(vn, "kpc yr^-1"),
    }


@PostprocessorBase.dataclass
class SurfaceFlux(PostprocessorBase[dict[str, SimArray]]):
    """Measure flux from a Pipeline with surface, velocity and optional density.

    Parameters
    ----------
    velocity_field : str, default "values"
        Grid key for xyz velocities in km/s.
    density_field : str, default "density"
        Grid key for mass density in Msol/kpc³.
    source : Pipeline
        Surface and velocity measurements named surface and velocity, optionally
        density.

    Returns
    -------
    dict
        .run(sim).value contains signed face flux, inflow, outflow and net totals
        for volume or mass per unit time.

    See Also
    --------
    surface_flux : Supply a detached mesh and velocity samples.

    Notes
    -----
    At each triangle centroid multiply area by the velocity component along the
    oriented normal, then by density if supplied. Reversing the normals changes
    the sign of the net flux.

    Examples
    --------
    Use box_bins with xyz edges [0, 1, 2] kpc per axis. The snapshot layer has one
    particle at each cell centre, 3 Msol at x = 0.5 and 1 Msol at x = 1.5 kpc. All
    velocities are 10 km/s along +x.

    >>> import numpy as np
    >>> from pynbodyext.properties import SurfaceFlux, ParticleDeposit, IsoSurface
    >>> from pynbodyext.calculate import Pipeline
    >>> mass = ParticleDeposit(box_bins)
    >>> mesh = IsoSurface(2, source=mass)
    >>> speed = ParticleDeposit(box_bins, "vel", weight_field="mass")
    >>> src = Pipeline({"surface": mesh, "velocity": speed, "density": mass})
    >>> out = SurfaceFlux(source=src)(layer)
    >>> np.testing.assert_allclose(out["net"].in_units("Msol km s^-1 kpc^-1"), 20)
    """

    signature_name = "pynbodyext.properties.SurfaceFlux"
    velocity_field: str = "values"
    density_field: str = "density"

    def process(self, value: Any) -> dict[str, SimArray]:
        """Integrate velocity normal to the surface for volume flux or include density for mass flux."""
        return surface_flux(
            value["surface"],
            value["velocity"],
            density=value.get("density"),
            velocity_field=self.velocity_field,
            density_field=self.density_field,
        )
