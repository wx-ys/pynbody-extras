"""Face-connected adaptive Cartesian leaf fields in physical coordinates."""

from collections.abc import Iterator, Mapping, Sequence
from typing import Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap

from pynbodyext.calculate import Param, PropertyBase
from pynbodyext.properties.fields import (
    _accumulate,
    _kernel_pairs,
    _lengths,
    _mean,
    _physical_unit,
    _points,
    _read,
    _scale,
    _stencil,
)
from pynbodyext.properties.products import _unit
from pynbodyext.util._integers import check_integer
from pynbodyext.util.arrays import array_unit_source, has_negative_weight

from .grid_rays import _Chords, _chords, _freeze, _point, _stats, _units

__all__ = ["LeafGrid", "leaf_deposit", "leaf_sample", "leaf_ray", "leaf_gradient"]

_Grid = Mapping[str, Any]
_BITS = np.array([4, 2, 1])
_OCTANTS = (np.arange(8)[:, None] & _BITS) != 0
_RESERVED = {
    "axes",
    "lower",
    "upper",
    "periodic",
    "method",
    "volume",
    "width",
    "count",
    "center",
    "level",
    "node_center",
    "parent",
    "first_child",
    "leaf_index",
    "leaf_node",
    "face_pairs",
    "face_area",
    "face_axis",
    "mass",
    "density",
}


def _wrapped(xyz: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    wrapped = (xyz - lo) % (hi - lo) + lo
    return np.where(wrapped == hi, lo, wrapped)


def _build(xyz: np.ndarray, params: Any) -> dict[str, Any]:
    """Refine all occupied branches in parallel. Empty siblings keep volume."""
    low, high = np.asarray(params.lower), np.asarray(params.upper)
    if params.periodic:
        xyz = _wrapped(xyz, low, high)
    else:
        xyz = xyz[np.all((xyz >= low) & (xyz <= high), axis=1)]
    parents = [np.array([-1])]
    children, centers, widths, levels, counts = [], [], [], [], []
    a, b = low[None, :], high[None, :]
    group = np.zeros(len(xyz), dtype=np.intp)
    offset = 0
    for depth in range(params.max_depth + 1):
        count = np.bincount(group, minlength=len(a))
        middle = a + (b - a) * 0.5
        if not ((a < middle) & (middle < b)).all():
            raise ValueError("Requested leaf centers are not representable at this precision.")
        split = (depth < params.min_depth) | ((count > params.max_particles) & (depth < params.max_depth))
        refined = np.flatnonzero(split)
        start = offset + len(a)
        if 1 + 7 * ((start - 1) // 8 + len(refined)) > params.max_leaves:
            raise ValueError("Refinement exceeds max_leaves. Reduce minimum depth or increase particle capacity.")
        child = np.full(len(a), -1)
        child[split] = start + 8 * np.arange(len(refined))
        children.append(child)
        centers.append(middle)
        widths.append((b - a)[~split])
        levels.append(np.full(len(a) - len(refined), depth))
        counts.append(count[~split])
        if not len(refined):
            break
        parents.append(np.repeat(refined + offset, 8))
        keep = split[group]
        xyz = xyz[keep]
        group = group[keep]
        group = child[group] - start + (xyz >= middle[group]) @ _BITS
        parent = refined[:, None]
        a = np.where(_OCTANTS, middle[parent], a[parent]).reshape(-1, 3)
        b = np.where(_OCTANTS, b[parent], middle[parent]).reshape(-1, 3)
        offset = start
    first = np.concatenate(children)
    leaf = np.flatnonzero(first < 0)
    index = np.full(len(first), -1)
    index[leaf] = np.arange(len(leaf))
    width = np.concatenate(widths)
    volume = width.prod(axis=1)
    if not np.all((volume > 0) & np.isfinite(volume)):
        raise ValueError("Leaf volumes must be finite and positive.")
    center = np.concatenate(centers)
    return {
        "axes": tuple("xyz"),
        "lower": SimArray(low.copy(), "kpc"),
        "upper": SimArray(high.copy(), "kpc"),
        "periodic": params.periodic,
        "method": params.method,
        "node_center": SimArray(center, "kpc"),
        "parent": np.concatenate(parents),
        "first_child": first,
        "leaf_node": leaf,
        "leaf_index": index,
        "center": SimArray(center[leaf], "kpc"),
        "width": SimArray(width, "kpc"),
        "volume": SimArray(volume, "kpc^3"),
        "level": np.concatenate(levels),
        "count": np.concatenate(counts),
    }


def _faces(tree: _Grid) -> dict[str, Any]:
    """Recursively tile each internal interface with disjoint leaf faces."""
    first = tree["first_child"]
    index = tree["leaf_index"]
    base = first[first >= 0, None]
    axes, adjacency = [], []
    for axis in range(3):
        low = np.flatnonzero(~_OCTANTS[:, axis])
        high = np.flatnonzero(_OCTANTS[:, axis])
        a, b = (base + low).ravel(), (base + high).ravel()
        if tree["periodic"] and len(base):
            a, b = np.append(a, 0), np.append(b, 0)
        while len(a):
            arrived = (first[a] < 0) & (first[b] < 0)
            adjacency.append(np.column_stack((index[a[arrived]], index[b[arrived]])))
            axes.append(np.full(arrived.sum(), axis))
            a, b = a[~arrived, None], b[~arrived, None]
            a = np.where(first[a] < 0, a, first[a] + high).ravel()
            b = np.where(first[b] < 0, b, first[b] + low).ravel()
    pairs = np.concatenate(adjacency) if adjacency else np.empty((0, 2), dtype=np.intp)
    normals = np.concatenate(axes) if axes else np.empty(0, dtype=np.intp)
    small = np.where(tree["level"][pairs[:, 0]] > tree["level"][pairs[:, 1]], pairs[:, 0], pairs[:, 1])
    area = np.asarray(tree["volume"])[small] / np.asarray(tree["width"])[small, normals]
    return {"face_pairs": pairs, "face_axis": normals, "face_area": SimArray(area, "kpc^2")}


def _locate(tree: _Grid, xyz: np.ndarray) -> np.ndarray:
    lo, hi = np.asarray(tree["lower"]), np.asarray(tree["upper"])
    if tree["periodic"]:
        xyz = _wrapped(xyz, lo, hi)
    first = tree["first_child"]
    centers = np.asarray(tree["node_center"])
    node = np.zeros(len(xyz), dtype=np.intp)
    active = np.flatnonzero(np.all((xyz >= lo) & (xyz <= hi), axis=1))
    result = np.full(len(xyz), -1)
    while len(active):
        current = node[active]
        child = first[current]
        leaf = child < 0
        result[active[leaf]] = tree["leaf_index"][current[leaf]]
        active = active[~leaf]
        node[active] = child[~leaf] + (xyz[active] >= centers[current[~leaf]]) @ _BITS
    return result


def _pairs(tree: _Grid, xyz: np.ndarray, smooth: Any) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    cells = _locate(tree, xyz)
    inside = np.flatnonzero(cells >= 0)
    if smooth is not None:
        h = _lengths(smooth)
        if h.shape != (len(xyz),) or np.any(h <= 0) or np.ma.is_masked(smooth):
            raise ValueError("Supply one positive smoothing length per member.")
        lengths = np.asarray(tree["upper"]) - np.asarray(tree["lower"]) if tree["periodic"] else None
        volume = np.asarray(tree["volume"])
        resolved = np.zeros(len(inside), dtype=bool)
        for row, dest, kernel in _kernel_pairs(xyz[inside], h[inside], np.asarray(tree["center"]), lengths):
            if len(row):
                weights = kernel * volume[dest]
                norm = np.bincount(row - row[0], weights=weights)
                resolved[row] = True
                yield inside[row], dest, weights / norm[row - row[0]]
        inside = inside[~resolved]
        if len(inside) and np.ptp(tree["level"]) == 0:
            # The regular SPH deposit uses CIC when no cell center is
            # resolved. Translate its C-order cell indices to octree order.
            lo, hi = np.asarray(tree["lower"]), np.asarray(tree["upper"])
            n = 2 ** int(tree["level"][0])
            edges = tuple(np.linspace(a, b, n + 1) for a, b in zip(lo, hi, strict=True))
            points = _wrapped(xyz[inside], lo, hi) if tree["periodic"] else xyz[inside]
            for rows, flat, fractions in _stencil(points, edges, "cic", tree["periodic"]):
                centers = lo + (np.column_stack(np.unravel_index(flat, (n,) * 3)) + 0.5) * ((hi - lo) / n)
                yield inside[rows], _locate(tree, centers), fractions
            return
    yield inside, cells[inside], np.ones(len(inside))


def _column(values: Any, n: int) -> tuple[np.ndarray, Any]:
    source = array_unit_source(values)
    raw = np.asarray(values)
    if raw.shape[:1] != (n,) or raw.dtype.kind not in "iuf" or np.ma.is_masked(values) or not np.isfinite(raw).all():
        raise ValueError("Supply a finite field for every particle.")
    unit = _unit(source)
    physical = _physical_unit(unit)
    context = source.conversion_context() if hasattr(source, "conversion_context") else {}
    return np.asarray(raw, dtype=float) * unit.ratio(physical, **context), physical


def leaf_deposit(
    tree: _Grid, positions: Any, values: Any, *, weights: Any = None, smooth: Any = None
) -> dict[str, SimArray]:
    """Accumulate another particle field on existing leaves, without changing the tree.

    Parameters
    ----------
    tree : mapping
        LeafGrid result with physical geometry and leaf indices.
    positions : array-like
        Particle xyz positions in kpc with shape (N, 3).
    values : array-like
        One scalar or vector per particle.
    weights : array-like, optional
        Nonnegative scalar averaging weights of length N.
    smooth : array-like, optional
        Particle smoothing lengths in kpc for spline deposition.

    Returns
    -------
    dict
        Leaf values and either density per cubic kpc or the accumulated weight.

    See Also
    --------
    leaf_sample : Query a field at arbitrary points.

    Notes
    -----
    Use (n, 3) positions and optional smoothing lengths in physical kpc.
    With nonnegative weights return the weighted mean and weight sum.
    Otherwise return totals and totals per volume. Empty means are NaN.
    Without smooth, place each particle in its containing leaf. With smooth
    use a volume-weighted cubic spline at leaf centers, normalized per
    particle. If no center is reached use CIC on uniformly refined trees
    and the containing leaf on mixed levels.

    Examples
    --------
    Use two 1 Msol gas particles at (0.5, 0.5, 0.5) and (1.5, 0.5, 0.5) kpc.

    >>> import numpy as np
    >>> from pynbodyext.properties import leaf_deposit, LeafGrid
    >>> tree = LeafGrid([0] * 3, [2] * 3, max_particles=1)(gas)
    >>> out = leaf_deposit(tree, gas["pos"], gas["mass"])
    >>> np.testing.assert_allclose(out["values"].in_units("Msol"), tree["mass"])
    """
    xyz = _points(positions, 3)
    if xyz.ndim != 2 or np.ma.is_masked(positions):
        raise ValueError("Supply positions with shape (n,3).")
    data, unit = _column(values, len(xyz))
    w = None
    if weights is not None:
        w, wunit = _column(weights, len(xyz))
        if w.ndim != 1 or np.any(w < 0):
            raise ValueError("Weights must be nonnegative scalars.")
    total, norm = _accumulate(data, _pairs(tree, xyz, smooth), len(tree["volume"]), w)
    if w is not None:
        return {"values": SimArray(_mean(total, norm), unit), "weight": SimArray(norm, wunit)}
    return {
        "values": SimArray(total, unit),
        "density": SimArray(_scale(total, 1 / np.asarray(tree["volume"])), unit / units.kpc**3),
    }


@PropertyBase.dataclass
class LeafGrid(PropertyBase[dict[str, Any]]):
    """Deposit particles on a sparse octree spanning lower to upper in kpc.

    Parameters
    ----------
    lower, upper : array-like
        Opposite xyz corners in physical kpc.
    max_particles : int, default 32
        Refine cells exceeding this count until the depth limit.
    max_depth : int, default 8
        Maximum subdivision level, starting with root level zero.
    min_depth : int, default 0
        Refine all cells through this level.
    max_leaves : int, default 1000000
        Safety limit on the number of terminal cells.
    fields : sequence of str, optional
        Additional particle fields to average with mass weights.
    periodic : bool, default False
        Wrap positions into the root box.
    method : {"ngp", "sph"}
        Use geometric assignment (default) or normalized SPH deposits.
    smooth_field : str, default "smooth"
        SPH smoothing length h in position-compatible units.

    Returns
    -------
    dict
        .run(sim).value contains tree links and per-leaf geometry, mass (Msol),
        volume (kpc³), density and optional mass-weighted fields.

    See Also
    --------
    leaf_sample : Locate points in the same octree without loading particles.

    Notes
    -----
    Each internal node owns eight consecutive children in xyz C order.
    Node arrays parent, first_child and leaf_index use -1 for missing links.
    leaf_node maps leaf rows back to nodes. center, width, volume, level,
    count and all deposited quantities are leaf ordered. Each face_pairs
    row is oriented along positive face_axis, including periodic seams.
    face_area covers the shared patch. Empty leaves remain queryable.

    Refine to min_depth, then refine overfull leaves up to max_depth.
    A split assigns ties to the high side. The outer box includes the
    upper edge unless periodic. Nonperiodic exterior particles are ignored.
    count is geometric membership. mass and density are conservative NGP
    deposits or normalized center SPH deposits. Additional fields are mass
    weighted and undefined in zero-mass leaves. Filter or transform upstream.

    Examples
    --------
    Use two 1 Msol gas particles at (0.5, 0.5, 0.5) and (1.5, 0.5, 0.5) kpc.

    >>> import numpy as np
    >>> from pynbodyext.properties import LeafGrid
    >>> tree = LeafGrid([0] * 3, [2] * 3, max_particles=1)(gas)
    >>> np.testing.assert_allclose(tree["volume"].sum(), 8)
    >>> np.testing.assert_allclose(tree["mass"].sum(), 2)
    """

    signature_name = "pynbodyext.properties.LeafGrid"
    lower: Any = Param.static()
    upper: Any = Param.static()
    max_particles: int = Param.static(default=32, kw_only=True)
    max_depth: int = Param.static(default=8, kw_only=True)
    min_depth: int = Param.static(default=0, kw_only=True)
    max_leaves: int = Param.static(default=1_000_000, kw_only=True)
    fields: Sequence[str] = Param.static(default=(), kw_only=True)
    periodic: bool = Param.static(default=False, kw_only=True)
    method: str = Param.static(default="ngp", kw_only=True)
    smooth_field: str = Param.static(default="smooth", kw_only=True)

    def __post_init__(self) -> None:
        check_integer(self.max_particles, "max_particles")
        check_integer(self.max_depth, "max_depth", minimum=0)
        check_integer(self.min_depth, "min_depth", minimum=0)
        check_integer(self.max_leaves, "max_leaves")
        if self.min_depth > self.max_depth or self.min_depth > (int(self.max_leaves).bit_length() - 1) // 3:
            raise ValueError("Choose compatible min_depth, max_depth and max_leaves.")
        if not isinstance(self.periodic, bool) or self.method not in ("ngp", "sph"):
            raise ValueError("Supply boolean periodic and method 'ngp' or 'sph'.")
        if isinstance(self.fields, str) or any(
            not isinstance(k, str) or not k.strip() for k in (*self.fields, self.smooth_field)
        ):
            raise ValueError("Supply a sequence of field names.")
        if len(set(self.fields)) != len(self.fields) or _RESERVED.intersection(self.fields):
            raise ValueError("Choose distinct fields without shadowing leaf data.")
        lo, hi = _point(self.lower), _point(self.upper)
        if np.any(hi <= lo) or np.ma.is_masked(self.lower) or np.ma.is_masked(self.upper):
            raise ValueError("Upper bounds must exceed lower bounds.")
        _freeze(self, lower=lo, upper=hi, fields=tuple(self.fields))

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, Any]:
        """Build an adaptive octree and deposit particle mass and requested fields on its leaves."""
        xyz, _ = _read(sim, "pos", "kpc")
        mass, _ = _read(sim, "mass", "Msol")
        if xyz.shape != (len(sim), 3) or mass.ndim != 1 or np.any(mass < 0):
            raise ValueError("Supply xyz positions and nonnegative particle masses.")
        tree = _build(xyz, params)
        tree.update(_faces(tree))
        h = _read(sim, params.smooth_field, "kpc")[0] if params.method == "sph" else None
        # Concatenate components so all fields share one kernel search.
        columns = [mass]
        shapes = {}
        for key in params.fields:
            data, unit = _read(sim, key, None)
            shapes[key] = (data.shape[1:], unit)
            columns.append(_scale(data, mass).reshape(len(sim), int(np.prod(data.shape[1:]))))
        matrix = np.column_stack(columns)
        total, _ = _accumulate(matrix, _pairs(tree, xyz, h), len(tree["volume"]), None)
        tree["mass"] = SimArray(total[:, 0].copy(), "Msol")
        tree["density"] = tree["mass"] / tree["volume"]
        start = 1
        for key, (shape, unit) in shapes.items():
            stop = start + int(np.prod(shape))
            tree[key] = SimArray(_mean(total[:, start:stop], total[:, 0]).reshape(-1, *shape), unit)
            start = stop
        return tree


def _field(tree: _Grid, name: str) -> SimArray:
    data = tree[name]
    raw = np.asarray(data)
    if raw.ndim not in (1, 2) or len(raw) != len(tree["volume"]) or raw.dtype.kind not in "iuf":
        raise ValueError("Supply one scalar or vector per leaf.")
    if np.ma.is_masked(data):
        raw = np.where(np.ma.getmaskarray(data), np.nan, raw)
    return SimArray(raw, _unit(data))


def leaf_sample(tree: _Grid, points: Any, *, field: str = "density") -> dict[str, Any]:
    """Read the scalar or vector field of the leaf containing each point.

    Parameters
    ----------
    tree : mapping
        LeafGrid result with physical geometry and leaf indices.
    points : array-like
        Physical positions in kpc, shape (..., 3) with xyz last.
    field : str, default "density"
        Name of the quantity indexed by leaf.

    Returns
    -------
    dict
        Containing leaf index, inside and valid masks and values in the original
        field units.

    See Also
    --------
    sample_grid : Interpolate regular grid values instead.

    Notes
    -----
    Each sample inherits its containing leaf value without interpolation. Outside
    a nonperiodic tree the index is -1 and the value is NaN.

    Examples
    --------
    Use two 1 Msol gas particles at (0.5, 0.5, 0.5) and (1.5, 0.5, 0.5) kpc.

    >>> import numpy as np
    >>> from pynbodyext.properties import leaf_sample, LeafGrid
    >>> tree = LeafGrid([0] * 3, [2] * 3, max_particles=1)(gas)
    >>> out = leaf_sample(tree, [[0.5, 0.5, 0.5], [3, 3, 3]])
    >>> np.testing.assert_allclose(out["values"], [1, np.nan])
    >>> assert out["index"][1] == -1
    """
    xyz = _points(points, 3)
    if np.ma.is_masked(points):
        raise ValueError("Supply unmasked points.")
    data = _field(tree, field)
    shape = xyz.shape[:-1]
    index = _locate(tree, xyz.reshape(-1, 3))
    inside = index >= 0
    result = np.full((len(index), *data.shape[1:]), np.nan)
    result[inside] = np.asarray(data)[index[inside]]
    valid = np.isfinite(result) if result.ndim == 1 else np.isfinite(result).all(axis=1)
    return {
        "index": index.reshape(shape),
        "inside": inside.reshape(shape),
        "valid": valid.reshape(shape),
        "values": SimArray(result.reshape((*shape, *data.shape[1:])), data.units),
    }


def _trace(tree: _Grid, start: np.ndarray, end: np.ndarray) -> _Chords:
    """Clip to root images, then split only visited branches at their midplanes."""
    lo, hi = np.asarray(tree["lower"]), np.asarray(tree["upper"])
    box = {
        "axes": tuple("xyz"),
        "edges": tuple(zip(lo, hi, strict=True)),
        "periodic": tree["periodic"],
        "include_rightmost": (True,) * 3,
    }
    root = _chords(box, start, end)
    delta = end - start
    offset = np.zeros_like(root.entry)
    if tree["periodic"]:
        offset = np.floor(((root.entry + root.exit) * 0.5 - lo) / (hi - lo)) * (hi - lo)
    left = (root.depth - root.length * 0.5) / root.distance
    right = (root.depth + root.length * 0.5) / root.distance
    node = np.zeros(len(left), dtype=np.intp)
    origin = start - offset
    if tree["periodic"]:
        # An axis-parallel segment on a box face must use the same
        # rounding convention as point lookup for its entire length.
        origin[:, delta == 0] = _wrapped(start, lo, hi)[delta == 0]
    pairs = []
    centers = np.asarray(tree["node_center"])
    while len(node):
        child = tree["first_child"][node]
        leaf = child < 0
        if leaf.any():
            pairs.append((left[leaf], right[leaf], tree["leaf_index"][node[leaf]]))
        if leaf.all():
            break
        mid = centers[node[~leaf]]
        origin = origin[~leaf]
        a, b = left[~leaf, None], right[~leaf, None]
        cuts = np.divide(mid - origin, delta, where=delta != 0, out=np.full_like(mid, np.inf))
        t = np.hstack((a, np.sort(np.clip(cuts, a, b), axis=1), b))
        row, col = np.nonzero(np.diff(t, axis=1) > 8 * np.finfo(float).eps)
        left, right = t[row, col], t[row, col + 1]
        origin = origin[row]
        pos = origin + (0.5 * (left + right))[:, None] * delta
        node = child[~leaf][row] + (pos >= mid[row]) @ _BITS
    if not pairs:
        return root._replace(indices=np.empty((0, 1), dtype=np.intp))
    left, right, indices = (np.concatenate(part) for part in zip(*pairs, strict=True))
    order = np.argsort(left)
    left, right = left[order], right[order]
    return _Chords(
        indices[order, None],
        start + left[:, None] * delta,
        start + right[:, None] * delta,
        (left + right) * (0.5 * root.distance),
        (right - left) * root.distance,
        root.distance,
    )


def leaf_ray(
    tree: _Grid, start: Any, end: Any, *, field: str = "density", weight_field: str | None = None
) -> dict[str, Any]:
    """Integrate along a finite segment through leaf cells, in traversal order.

    Parameters
    ----------
    tree : mapping
        LeafGrid result with physical geometry and leaf indices.
    start, end : array-like
        Distinct xyz endpoints in physical kpc.
    field : str, default "density"
        Name of the quantity indexed by leaf.
    weight_field : str, optional
        Leaf weight for moments along the path.

    Returns
    -------
    dict
        Leaf indices, traversed lengths in kpc, integral in field units times kpc,
        moments and coverage.

    See Also
    --------
    grid_ray : Integrate through a Cartesian grid.

    Notes
    -----
    Bare coordinates are physical kpc. Statistics and coverage follow grid_ray.
    Indices address leaf rows. Periodic segments keep their full displacement.

    For each intersected leaf multiply its field value by the chord length before
    summing.

    Examples
    --------
    Use two 1 Msol gas particles at (0.5, 0.5, 0.5) and (1.5, 0.5, 0.5) kpc.

    >>> import numpy as np
    >>> from pynbodyext.properties import leaf_ray, LeafGrid
    >>> tree = LeafGrid([0] * 3, [2] * 3, max_particles=1)(gas)
    >>> ray = leaf_ray(tree, [0, 0.5, 0.5], [2, 0.5, 0.5])
    >>> np.testing.assert_allclose(ray["integral"].in_units("Msol kpc^-2"), 2)
    """
    data = _field(tree, field)
    weight = None if weight_field is None else _field(tree, weight_field)
    if data.ndim != 1 or (weight is not None and (weight.ndim != 1 or has_negative_weight(weight))):
        raise ValueError("Ray statistics require scalar fields and nonnegative weights.")
    if np.ma.is_masked(start) or np.ma.is_masked(end):
        raise ValueError("Use unmasked endpoints.")
    chords = _trace(tree, _point(start), _point(end))
    stats = _stats(chords, data, weight)
    ids = chords.indices[:, 0]
    values = data[ids]
    return dict(
        indices=ids,
        entry=SimArray(chords.entry, "kpc"),
        exit=SimArray(chords.exit, "kpc"),
        length=SimArray(chords.length, "kpc"),
        depth=SimArray(chords.depth, "kpc"),
        distance=SimArray(chords.distance, "kpc"),
        values=values,
        valid=np.isfinite(np.asarray(values)),
        **{k: SimArray(stats[k], u) for k, u in _units(data, weight).items()},
    )


def leaf_gradient(tree: _Grid, *, field: str = "density") -> dict[str, Any]:
    """Fit scalar or vector derivatives from finite face neighbors.

    Parameters
    ----------
    tree : mapping
        LeafGrid result with physical geometry and leaf indices.
    field : str, default "density"
        Name of the quantity indexed by leaf.

    Returns
    -------
    dict
        Per-leaf gradient in field units per kpc, with a valid mask for the
        derivative fits.

    See Also
    --------
    leaf_sample : Read the original field at specific locations.

    Notes
    -----
    Each row fits differences per unit separation with shared area weights.
    The last axis is the derivative along physical xyz. Missing cells and
    neighborhoods that do not span three dimensions give NaN gradients.

    Examples
    --------
    Use two 1 Msol gas particles at (0.5, 0.5, 0.5) and (1.5, 0.5, 0.5) kpc.

    >>> import numpy as np
    >>> from pynbodyext.properties import leaf_gradient, LeafGrid
    >>> tree = LeafGrid([0] * 3, [2] * 3, max_particles=1)(gas)
    >>> tree["height"] = tree["center"][:, 2]
    >>> out = leaf_gradient(tree, field="height")
    >>> np.testing.assert_allclose(out["gradient"][:, 2], 1)
    >>> np.testing.assert_allclose(out["gradient"][:, :2], 0, atol=1e-14)
    """
    data = _field(tree, field)
    values = np.asarray(data, dtype=float).reshape(len(data), -1)
    xyz = np.asarray(tree["center"])
    a, b = tree["face_pairs"].T
    finite = np.isfinite(values).all(axis=1)
    use = finite[a] & finite[b]
    a, b = a[use], b[use]
    delta = xyz[b] - xyz[a]
    if tree["periodic"]:
        axis = tree["face_axis"][use]
        row = np.arange(len(axis))
        span = np.asarray(tree["upper"]) - np.asarray(tree["lower"])
        delta[row, axis] += np.where(delta[row, axis] <= 0, span[axis], 0)
    w = np.asarray(tree["face_area"])[use] / np.sum(delta**2, axis=1)
    moment = np.zeros((len(values), 3, 3))
    rhs = np.zeros((len(values), 3, values.shape[1]))
    weighted = delta[:, :, None] * w[:, None, None]
    for dest in (a, b):
        np.add.at(moment, dest, weighted * delta[:, None, :])
        np.add.at(rhs, dest, weighted * (values[b] - values[a])[:, None, :])
    eigen = np.linalg.eigvalsh(moment)
    valid = eigen[:, 0] > 1e-12 * eigen[:, -1]
    result = np.full_like(rhs, np.nan)
    result[valid] = np.linalg.solve(moment[valid], rhs[valid])
    gradient = result.swapaxes(1, 2).reshape((*data.shape, 3))
    return {"gradient": SimArray(gradient, data.units / units.kpc), "valid": valid}
