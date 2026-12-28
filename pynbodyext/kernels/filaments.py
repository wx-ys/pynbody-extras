"""Segment geometry, arc length and local frames of spatial filament networks."""

from collections.abc import Iterator, Mapping, Sequence
from typing import Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray
from scipy.ndimage import gaussian_filter1d
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from pynbodyext.kernels.neighbourhood import minimum_image
from pynbodyext.util._integers import as_integer
from pynbodyext.util.arrays import lengths_in_kpc, scalar_in_units

__all__ = ["filament_graph", "filament_frame", "filament_distance"]

_Graph = Mapping[str, Any]
_XYZ = ("x", "y", "z")
_PAIR_BATCH = 65536


def _length(value: Any, name: str, *, zero: bool = False) -> float:
    r = scalar_in_units(value, "kpc", name)
    if r < 0 or (not zero and r == 0):
        raise ValueError(f"{name} must be {'nonnegative' if zero else 'positive'}.")
    return r


def _subdivisions(length: np.ndarray, spacing: float) -> np.ndarray:
    """Reject unrepresentable counts before converting or accumulating indices."""
    with np.errstate(over="ignore", divide="ignore", under="ignore"):
        count = np.maximum(1, np.ceil(length / spacing))
        # The integer part of the last half-index must still have a
        # representable half step, even for a single very long link.
        if count.sum() > min(2**52, np.iinfo(np.intp).max - 1):
            raise ValueError("The requested spacing is too small to index distinct samples.")
    return count.astype(np.intp)


def _axes(axes: Sequence[str]) -> tuple[str, ...]:
    a = tuple(axes)
    if len(a) not in (2, 3) or len(set(a)) != len(a) or not set(a).issubset(_XYZ):
        raise ValueError("Use two or three distinct spatial axes. Select a 2-D channel or moment from PPV first.")
    return tuple(k for k in _XYZ if k in a)


def _box(g: _Graph) -> np.ndarray | None:
    return lengths_in_kpc(g["boxsize"]) if g["periodic"] else None


def _paths(n: int, links: np.ndarray) -> tuple[np.ndarray, list[list[int]]]:
    """Walk each link once, starting with maximal non-branching paths."""
    adj: list[list[int]] = [[] for _ in range(n)]
    for i, j in links.tolist():
        adj[i].append(j)
        adj[j].append(i)
    deg = np.fromiter(map(len, adj), dtype=np.intp, count=n)
    seen: set[tuple[int, int]] = set()
    paths = []
    for start in np.concatenate((np.flatnonzero(deg != 2), np.flatnonzero(deg == 2))).tolist():
        for second in adj[start]:
            if (start, second) in seen:
                continue
            path = [start]
            i, j = start, second
            while True:
                path.append(j)
                seen.add((i, j))
                seen.add((j, i))
                if len(adj[j]) != 2 or j == start:
                    break
                a, b = adj[j]
                i, j = j, b if a == i else a
            paths.append(path)
    return deg, paths


def _prune(
    vertices: np.ndarray, links: np.ndarray, box: np.ndarray | None, cut: float
) -> tuple[np.ndarray, np.ndarray]:
    """Prune short free arms simultaneously, preserving connectivity of survivors."""
    keep = np.ones(len(vertices), dtype=bool)
    if cut > 0:
        while len(links):
            degree, paths = _paths(len(vertices), links)
            before = len(links)
            for path in paths:
                if degree[path[0]] != 1 and degree[path[-1]] != 1:
                    continue
                distance = np.linalg.norm(minimum_image(np.diff(vertices[path], axis=0), box), axis=1).sum()
                if distance < cut:
                    keep[path[1:-1]] = False
                    for end in (path[0], path[-1]):
                        if degree[end] == 1:
                            keep[end] = False
            links = links[keep[links].all(axis=1)]
            if before == len(links):
                break
        keep = np.bincount(links.ravel(), minlength=len(vertices)) > 0
    return keep, (np.cumsum(keep) - 1)[links]


def _branch_geometry(
    points: np.ndarray, ids: np.ndarray, ptr: np.ndarray, box: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray]:
    """Check and measure each link once, keeping the traversal order for sums."""
    # In the concatenated walks, each final vertex lacks an outgoing link.
    starts = np.delete(np.arange(len(ids)), ptr[1:] - 1)
    steps = minimum_image(points[ids[starts + 1]] - points[ids[starts]], box)
    if np.any(np.all(steps == 0, axis=1)):
        raise ValueError("A link cannot have zero physical length.")
    lengths = np.linalg.norm(steps, axis=1)
    offsets = ptr - np.arange(len(ptr))
    length = np.empty(len(ptr) - 1)
    winding = np.zeros((len(length), points.shape[1]), dtype=np.intp)
    for k, (start, stop) in enumerate(zip(offsets[:-1], offsets[1:], strict=True)):
        length[k] = lengths[start:stop].sum()
        if box is not None:
            endpoint = points[ids[ptr[k + 1] - 1]] - points[ids[ptr[k]]]
            winding[k] = np.rint((steps[start:stop].sum(axis=0) - endpoint) / box)
    return length, winding


def filament_graph(
    vertices: Any,
    links: Any,
    *,
    axes: Sequence[str] | None = None,
    boxsize: Any = None,
    critical: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Index a measured spatial network into maximal branches and cycles.

    Parameters
    ----------
    vertices : array-like
        Finite (N, 2) or (N, 3) physical points. Bare coordinates are kpc.
    links : integer array
        Undirected (M, 2) zero-based vertex indices. No repeated or zero-length links.
    axes : sequence of str, optional
        Point columns in increasing Cartesian order, default xy or xyz.
    boxsize : length or array-like, optional
        Periods in kpc, one per spatial axis or a common scalar. Omit for open boundaries.
    critical : sequence of str, optional
        Explicit maximum, saddle or none label at each vertex. Defaults to none.

    Returns
    -------
    dict
        Detached vertices, links, degree, component and critical labels.
        Branch b uses branch_vertices[branch_ptr[b]:branch_ptr[b+1]].
        Ends, closed flags, integer winding and length in kpc are per branch.
        Isolated vertices have no branches.

    See Also
    --------
    filament_frame : Sample one ordered branch.
    filament_distance : Project points onto the links.

    Notes
    -----
    Vertex IDs determine traversal order. A loop includes its start again.
    Links use minimum-image increments. Supply intermediate vertices for
    long arcs. A branch number is local to this graph and carries no time
    or flow direction.

    Examples
    --------
    >>> from pynbodyext.properties import filament_graph
    >>> g = filament_graph([[0, 0], [3, 4]], [[0, 1]])
    >>> assert float(g["length"][0]) == 5
    """
    points = lengths_in_kpc(vertices).copy()
    if points.ndim != 2 or points.shape[1] not in (2, 3):
        raise ValueError("Supply a two- or three-dimensional vertex array.")
    n, d = points.shape
    names = _XYZ[:d] if axes is None else tuple(axes)
    if len(names) != d or names != _axes(names):
        raise ValueError("Supply spatial axes in increasing Cartesian order.")
    box = None
    if boxsize is not None:
        if isinstance(boxsize, str) or units.is_unit(boxsize) or np.ndim(boxsize) == 0:
            box = np.full(d, _length(boxsize, "boxsize"))
        else:
            box = lengths_in_kpc(boxsize).copy()
        if box.shape != (d,) or np.any(box <= 0):
            raise ValueError("Provide positive periods for each coordinate.")
    labels = np.full(n, "none", dtype="U7")
    if critical is not None:
        raw = np.asarray(critical)
        if raw.shape != (n,) or np.ma.is_masked(critical) or not np.isin(raw, ["none", "maximum", "saddle"]).all():
            raise ValueError("Provide one critical label per vertex (maximum, saddle or none).")
        labels[:] = raw
    pairs = np.asarray(links)
    if pairs.shape == (0,):
        pairs = np.empty((0, 2), dtype=np.intp)
    if (
        np.ma.is_masked(links)
        or pairs.ndim != 2
        or pairs.shape[1] != 2
        or pairs.dtype.kind not in "iu"
        or np.any(pairs < 0)
        or np.any(pairs >= n)
    ):
        raise ValueError("Supply pairs of in-range integer vertex indices.")
    pairs = np.sort(pairs.astype(np.intp), axis=1)
    pairs = pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))]
    if np.any(np.all(pairs[1:] == pairs[:-1], axis=1)):
        raise ValueError("Duplicate graph link.")
    degree, paths = _paths(n, pairs)
    sparse = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    _, component = connected_components(sparse, directed=False)
    ends = np.array([(p[0], p[-1]) for p in paths], dtype=np.intp).reshape(-1, 2)
    closed = ends[:, 0] == ends[:, 1]
    ids = np.array([i for p in paths for i in p], dtype=np.intp)
    ptr = np.cumsum([0, *(len(p) for p in paths)], dtype=np.intp)
    length, winding = _branch_geometry(points, ids, ptr, box)
    return {
        "method": "supplied",
        "axes": names,
        "periodic": box is not None,
        "boxsize": None if box is None else SimArray(box, "kpc"),
        "vertices": SimArray(points, "kpc"),
        "links": pairs,
        "degree": degree,
        "component": component,
        "critical": labels,
        "boundary": np.zeros(n, dtype=bool),
        "branch_ptr": ptr,
        "branch_vertices": ids,
        "ends": ends,
        "closed": closed,
        "winding": winding,
        "length": SimArray(length, "kpc"),
    }


def _branch(g: _Graph, branch: int) -> np.ndarray:
    i = as_integer(branch, "branch", 0)
    if i >= len(g["length"]):
        raise ValueError(f"Unknown branch {i}. Check the number of detected branches before measuring.")
    start, stop = g["branch_ptr"][i : i + 2]
    return np.asarray(g["branch_vertices"][start:stop])


def _unwrapped(g: _Graph, ids: np.ndarray) -> np.ndarray:
    p = lengths_in_kpc(g["vertices"])[ids]
    box = _box(g)
    if box is None:
        return p
    # Accumulate integer image changes, leaving non-crossing coordinates intact.
    images = np.rint(np.diff(p, axis=0) / box)
    p[1:] -= np.cumsum(images, axis=0) * box
    return p


def _arc(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # Never reconstruct local lengths by subtracting large arc coordinates.
    lengths = np.linalg.norm(np.diff(p, axis=0), axis=1)
    return np.r_[0.0, np.cumsum(lengths)], lengths


def _interp(p: np.ndarray, arc: np.ndarray, s: np.ndarray) -> np.ndarray:
    return np.column_stack([np.interp(s, arc, x) for x in p.T])


def _transport_normal(vector: np.ndarray, source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Minimal rotation of one or more normal vectors between tangent planes."""
    bisector = source + target
    denom = np.sum(bisector * bisector, axis=-1, keepdims=True)
    if np.any(denom < 1e-20):
        raise ValueError("Undefined frame at a tangent reversal.")
    return vector - bisector * (2 * np.sum(vector * bisector, axis=-1, keepdims=True) / denom)


def _parallel(t: np.ndarray) -> np.ndarray:
    """Transport a normal by the minimal rotation between successive tangents."""
    normal = np.empty_like(t)
    n = np.eye(3)[np.argmin(np.abs(t[0]))]
    n -= np.dot(n, t[0]) * t[0]
    normal[0] = n / np.linalg.norm(n)
    for i in range(1, len(t)):
        n = _transport_normal(normal[i - 1], t[i - 1], t[i])
        n -= np.dot(n, t[i]) * t[i]
        normal[i] = n / np.linalg.norm(n)
    return normal


def _smooth(p: np.ndarray, arc: np.ndarray, closed: bool, sigma: float) -> tuple[np.ndarray, np.ndarray]:
    """Smooth in arc length while retaining open ends or the original winding."""
    x = np.linspace(0, arc[-1], len(p))
    trend = p[0] + (p[-1] - p[0]) * (x / arc[-1])[:, None]
    residual = _interp(p, arc, x) - trend
    step = x[1]
    if closed:
        smooth = gaussian_filter1d(residual[:-1], sigma / step, axis=0, mode="wrap")
        smooth = np.vstack([smooth, smooth[:1]])
    else:
        # Odd reflection about zero residual fixes both ends.
        seq = np.vstack([residual, -residual[-2:0:-1]])
        smooth = gaussian_filter1d(seq, sigma / step, axis=0, mode="wrap")[: len(p)]
        smooth[[0, -1]] = 0
    return trend + smooth, x


def _directions(p: np.ndarray, lengths: np.ndarray, closed: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return tangents, curvature vectors and a local estimate of coordinate roundoff."""
    if np.any(lengths <= 0):
        raise ValueError("Smoothing collapsed part of the path.")
    secant = np.diff(p, axis=0) / lengths[:, None]
    previous = np.vstack([secant[-1 if closed else 0], secant])
    following = np.vstack([secant, secant[0 if closed else -1]])
    if np.any(np.linalg.norm(previous + following, axis=1) < 1e-10):
        raise ValueError("Undefined tangent at a reversal.")
    left = np.r_[lengths[-1], lengths]
    right = np.r_[lengths, lengths[0]]
    # The centred derivative on unequal intervals weights each unit
    # secant by the opposite interval. Its normal acceleration gives
    # exactly the reciprocal circumradius on a resolved circular arc.
    t = previous * right[:, None] + following * left[:, None]
    span = np.linalg.norm(t, axis=1)
    t /= span[:, None]
    curve = 2 * (following - previous) / (left + right)[:, None]
    curve -= t * np.sum(t * curve, axis=1)[:, None]

    # The norm of the weighted sum equals the chord between neighbours
    # (swapping the two lengths leaves its norm unchanged). Propagate
    # coordinate precision through kappa = 2 sin(turn) / chord. Short
    # edges far from the origin can amplify rounding quadratically.
    resolution = np.finfo(float).eps * np.linalg.norm(p, axis=1)
    if closed:
        resolution[0] = resolution[-1] = max(resolution[0], resolution[-1])
    edge_error = resolution[:-1] + resolution[1:]
    a = np.r_[edge_error[-1], edge_error]
    b = np.r_[edge_error, edge_error[0]]
    turn_error = a / left + b / right
    roundoff = (2 * turn_error + (a + b) * np.linalg.norm(curve, axis=1)) / span
    if not closed:
        roundoff[[0, -1]] = 0  # Endpoint curvature is zero by convention.
    return t, curve, roundoff


def _interpolate_directions(
    tangent: np.ndarray, curve: np.ndarray, arc: np.ndarray, s: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate curvature in the station's normal plane to preserve circular magnitude and inflections."""
    i = np.minimum(np.searchsorted(arc, s, side="right") - 1, len(arc) - 2)
    width = arc[i + 1] - arc[i]
    if np.any(width <= 0):
        raise ValueError("The arc coordinates cannot resolve adjacent vertices.")
    w = ((s - arc[i]) / width)[:, None]
    t = (1 - w) * tangent[i] + w * tangent[i + 1]
    norm = np.linalg.norm(t, axis=1)
    if np.any(norm < 1e-10):
        raise ValueError("Undefined tangent at a reversal.")
    t /= norm[:, None]
    left = _transport_normal(curve[i], tangent[i], t)
    right = _transport_normal(curve[i + 1], tangent[i + 1], t)
    return t, (1 - w) * left + w * right


def _station_lengths(intervals: np.ndarray, closed: bool) -> np.ndarray:
    """Share each arc interval between its two ends, joining the seam once."""
    half = intervals / 2
    if closed:
        return half + np.roll(half, 1)
    return np.r_[half, 0] + np.r_[0, half]


def filament_frame(
    skeleton: _Graph, branch: int = 0, *, spacing: Any = None, smoothing: Any = 0, reverse: bool = False
) -> dict[str, Any]:
    """Measure an ordered branch in arc length with a transported normal frame.

    Parameters
    ----------
    skeleton : mapping
        Spatial filament graph.
    branch : int, default 0
        Zero-based branch index.
    spacing : length, optional
        Maximum uniform sample spacing in kpc. Omit for the original
        vertices or, when smoothing, their count on a uniform arc grid.
    smoothing : length, default 0
        Gaussian standard deviation in kpc along the path. Zero retains the polyline.
    reverse : bool, default False
        Traverse the same stations in reverse, keeping the first point of a loop.

    Returns
    -------
    dict
        Position (unwrapped), arc coordinate s and station length ds in kpc,
        tangent, normal, optional binormal, curvature and curvature_roundoff
        in inverse kpc, nearest vertex, critical label, geometric region and
        boundary flag per station.

    See Also
    --------
    filament_graph : Build an index from vertices and links.

    Notes
    -----
    Weight each unit secant by the opposite edge length and normalize
    their sum. Project their difference over the mean edge length into
    the normal plane. Rotate curvature vectors into the station plane
    before interpolation. Estimate coordinate roundoff from the vertex
    magnitudes and the adjacent chord lengths. This first-order estimate
    excludes measurement noise and shape bias. Open ends use a one-sided
    tangent and zero curvature. The 3-D normal undergoes
    minimal rotation between tangents. Reversal holds the 3-D normal
    fixed at each station and flips the tangent and binormal. In two
    dimensions the left normal reverses with the tangent.
    Closed paths do not repeat the first sample. ds sums to the measured
    branch length after any smoothing. Map station labels through the
    original arc coordinate to its nearest input vertex.

    Examples
    --------
    >>> from pynbodyext.properties import filament_frame, filament_graph
    >>> g = filament_graph([[0, 0], [0, 4]], [[0, 1]])
    >>> f = filament_frame(g, spacing=1)
    >>> assert len(f["s"]) == 5 and float(f["ds"].sum()) == 4
    """
    if not isinstance(reverse, (bool, np.bool_)):
        raise ValueError("reverse must be boolean.")
    ids = _branch(skeleton, branch)
    p = _unwrapped(skeleton, ids)
    closed = bool(skeleton["closed"][branch])
    sigma = _length(smoothing, "smoothing", zero=True)
    raw_arc, intervals = _arc(p)
    arc = sampling = raw_arc
    if sigma:
        p, sampling = _smooth(p, raw_arc, closed, sigma)
        arc, intervals = _arc(p)
    t, curve, roundoff = _directions(p, intervals, closed)
    s = arc
    if spacing is not None:
        count = max(3 if closed else 1, int(_subdivisions(arc[-1:], _length(spacing, "spacing"))[0]))
        s = np.linspace(0, arc[-1], count + 1)
        intervals = np.full(count, arc[-1] / count)
        p = _interp(p, arc, s)
        t, curve = _interpolate_directions(t, curve, arc, s)
        roundoff = np.interp(s, arc, roundoff)
    # Smoothing starts from a uniform grid in the original arc coordinate.
    # Interpolate that coordinate back before assigning critical labels.
    if sigma or spacing is not None:
        source_s = np.interp(s, arc, sampling) if sigma else s
        ids = ids[np.searchsorted((raw_arc[1:] + raw_arc[:-1]) / 2, source_s)]
    ds = _station_lengths(intervals, closed)
    if closed:
        s, p, t, curve, roundoff, ids = (a[:-1] for a in (s, p, t, curve, roundoff, ids))
    out: dict[str, Any] = {}
    # Establish the azimuth once. Transporting from the opposite end can
    # rotate a discrete ring into different cells, changing its support.
    n = _parallel(t) if p.shape[1] == 3 else np.column_stack([-t[:, 1], t[:, 0]])
    if reverse:
        order = np.arange(len(s))[::-1]
        if closed:
            order = np.roll(order, 1)
        s = np.r_[0.0, np.cumsum(intervals[::-1])][: len(order)]
        p, ds, ids, curve, roundoff = (a[order] for a in (p, ds, ids, curve, roundoff))
        box = _box(skeleton)
        if box is not None:
            # Start the reverse walk in the image of its first vertex.
            p[int(closed) :] -= skeleton["winding"][branch] * box
        t = -t[order]
        n = n[order] if p.shape[1] == 3 else -n[order]
    if p.shape[1] == 3:
        out["binormal"] = np.cross(t, n)
    for key in ("thick", "undersampled", "refined"):
        if key in skeleton:
            out[key] = skeleton[key][ids]
    degree = skeleton["degree"][ids]
    critical = skeleton["critical"][ids]
    region = np.select(
        [critical == "saddle", critical == "maximum", degree > 2, degree == 1],
        ["saddle", "node", "junction", "endpoint"],
        default="interior",
    )
    return {
        **out,
        "branch": int(branch),
        "closed": closed,
        "reverse": bool(reverse),
        "length": SimArray(arc[-1], "kpc"),
        "s": SimArray(s, "kpc"),
        "ds": SimArray(ds, "kpc"),
        "position": SimArray(p, "kpc"),
        "tangent": t,
        "normal": n,
        "curvature_vector": SimArray(curve, "kpc^-1"),
        "curvature": SimArray(np.linalg.norm(curve, axis=1), "kpc^-1"),
        "curvature_roundoff": SimArray(roundoff, "kpc^-1"),
        "vertex": ids,
        "critical": critical,
        "degree": degree,
        "region": region,
        "boundary": skeleton["boundary"][ids],
    }


def _project(q: np.ndarray, v: np.ndarray, box: np.ndarray | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project offsets from the first endpoint. Check other images near a box cut."""
    q = minimum_image(q, box)
    vv = np.sum(v * v, axis=-1)

    def project(x: np.ndarray, u: np.ndarray, l2: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        factor = np.clip(np.sum(x * u, axis=-1) / l2, 0.0, 1.0)
        offset = x - factor[..., None] * u
        return np.sum(offset * offset, axis=-1), offset, factor

    d2, offset, factor = project(q, v, vv)
    if box is not None:
        # For each coordinate at most one alternative image can become
        # nearest anywhere on the segment. Check their Cartesian product.
        # q is the nearest image at the first endpoint. Only a crossing
        # of a half-period before the second endpoint can change that image.
        crosses = np.abs(q - v) >= 0.5 * box
        active = np.any(crosses, axis=-1)
        if active.any():
            base = q[active]
            shift = np.sign(base - v[active]) * box * crosses[active]
            for mask in range(1, 2 ** len(box)):
                alternative = base - shift * ((mask >> np.arange(len(box))) & 1)
                dist, off, f = project(alternative, v[active], vv[active])
                best = dist < d2[active]
                d2[active] = np.where(best, dist, d2[active])
                offset[active] = np.where(best[:, None], off, offset[active])
                factor[active] = np.where(best, f, factor[active])
    return np.sqrt(d2), offset, factor


def _wrap(x: np.ndarray, box: np.ndarray | None) -> np.ndarray:
    if box is None:
        return x
    w = x % box
    return np.where(w >= box, 0.0, w)


def _tie_radius(distance: np.ndarray) -> np.ndarray:
    """Roundoff tolerance depends on the local distance in kpc, even on widely separated networks."""
    return distance + 32 * np.finfo(float).eps * np.maximum(1.0, distance)


def _landmarks(g: _Graph, points: np.ndarray, branch: int | None, to: str) -> dict[str, Any]:
    """Query labelled vertices in the same minimum-image metric as links."""
    degree = g["degree"]
    choices = {
        "node": g["critical"] == "maximum",
        "saddle": g["critical"] == "saddle",
        "junction": degree > 2,
        "endpoint": degree == 1,
        "vertex": np.ones(len(degree), dtype=bool),
    }
    if to not in choices:
        raise ValueError("Choose spine, node, saddle, junction, endpoint or vertex for to.")
    ids = np.flatnonzero(choices[to])
    if branch is not None:
        ids = np.intersect1d(ids, _branch(g, branch))
    index = np.full(len(points), -1, dtype=np.intp)
    offset = np.full_like(points, np.nan)
    tie = np.zeros(len(points), dtype=bool)
    if len(ids):
        vertices = lengths_in_kpc(g["vertices"])
        box = _box(g)
        tree = cKDTree(_wrap(vertices[ids], box), boxsize=box)
        q = _wrap(points, box)
        dist, ix = tree.query(q, k=2)
        index = ids[ix[:, 0]]
        limit = _tie_radius(dist[:, 0])
        tie = dist[:, 1] <= limit
        for row in np.flatnonzero(tie):
            eligible = tree.query_ball_point(q[row], limit[row])
            index[row] = ids[min(eligible)]
        offset = minimum_image(points - vertices[index], box)
    return {
        "vertex": index,
        "tie": tie,
        "offset": SimArray(offset, "kpc"),
        "distance": SimArray(np.linalg.norm(offset, axis=-1), "kpc"),
        "closest": SimArray(points - offset, "kpc"),
    }


class _Segments:
    """Exact nearest segment queries with an admissible midpoint distance bound."""

    def __init__(self, g: _Graph, branch: int | None = None):
        self.box = _box(g)
        vertices = lengths_in_kpc(g["vertices"])
        self.d = vertices.shape[1]
        ids = np.asarray(g["branch_vertices"])
        ptr = np.asarray(g["branch_ptr"])
        starts = np.ones(len(ids), dtype=bool)
        starts[ptr[1:] - 1] = False
        index = np.flatnonzero(starts)
        owner = np.repeat(np.arange(len(ptr) - 1), np.diff(ptr) - 1)
        if branch is not None:
            _branch(g, branch)
            index = index[owner == branch]
            owner = owner[owner == branch]
        self.owner = owner
        self.a = vertices[ids[index]]
        self.v = minimum_image(vertices[ids[index + 1]] - self.a, self.box)
        self.length = np.linalg.norm(self.v, axis=1)
        self.s = np.empty(len(index))
        cuts = np.flatnonzero(np.diff(owner)) + 1
        for lo, hi in zip(np.r_[0, cuts], np.r_[cuts, len(owner)], strict=True):
            if hi > lo:
                self.s[lo:hi] = np.r_[0, np.cumsum(self.length[lo : hi - 1])]
        # A single remote long segment must not set the search radius for
        # every short link. Within a band, lengths differ by less than 8.
        mid = self.a + 0.5 * self.v
        rounding = np.linalg.norm((mid - self.a) - 0.5 * self.v, axis=1)
        exponent = np.frexp(self.length)[1]
        bands = (exponent.max(initial=0) - exponent) // 3
        self.groups = []
        for band in np.unique(bands):
            ix = np.flatnonzero(bands == band)
            tree = cKDTree(_wrap(mid[ix], self.box), boxsize=self.box)
            error = rounding[ix].max()
            self.groups.append((tree, ix, self.length[ix].max() * 0.5 + error, error))

    def candidates(self, points: np.ndarray, tolerance: float | None = None) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Yield all competitors of each point together, across length bands."""
        if not self.groups or not len(points):
            return
        q = _wrap(points, self.box)
        if tolerance is None:
            # Any midpoint gives an upper bound on the nearest distance.
            # Expand both bounds for rounding in translated coordinates.
            radius = np.full(len(points), np.inf)
            for tree, _, _, error in self.groups:
                np.minimum(radius, tree.query(q)[0] + error, out=radius)
            radius = _tie_radius(radius)
        else:
            radius = np.full(len(points), tolerance)
        cumulative = None
        if len(points) * len(self.v) > _PAIR_BATCH:
            sizes = np.zeros(len(q), dtype=np.intp)
            for tree, _, bound, _ in self.groups:
                sizes += tree.query_ball_point(q, _tie_radius(radius + bound), return_length=True)
            cumulative = np.r_[0, np.cumsum(sizes)]
        start = 0
        while start < len(q):
            end = len(q)
            if cumulative is not None:
                limit = cumulative[start] + _PAIR_BATCH
                end = max(start + 1, int(np.searchsorted(cumulative, limit, side="right")) - 1)
            rows, links = [], []
            for tree, ix, bound, _ in self.groups:
                hits = tree.query_ball_point(q[start:end], _tie_radius(radius[start:end] + bound), return_sorted=False)
                count = np.fromiter(map(len, hits), dtype=np.intp, count=end - start)
                if count.any():
                    rows.append(np.repeat(np.arange(start, end), count))
                    links.append(ix[np.concatenate(hits).astype(np.intp)])
            if links:
                yield np.concatenate(rows), np.concatenate(links)
            start = end

    def query(self, points: np.ndarray) -> dict[str, Any]:
        n = len(points)
        total = len(self.v)
        best = np.full(n, total, dtype=np.intp)
        distance = np.full(n, np.inf)
        offset = np.full_like(points, np.nan)
        s = np.full(n, np.nan)
        owner = np.full(n, -1, dtype=np.intp)
        tangent = np.full_like(points, np.nan)
        tie = np.zeros(n, dtype=bool)
        for row, ix in self.candidates(points):
            dis, off, f = _project(points[row] - self.a[ix], self.v[ix], self.box)
            np.minimum.at(distance, row, dis)
            eq = dis <= _tie_radius(distance[row])
            np.minimum.at(best, row[eq], ix[eq])
            chosen = best[row] == ix
            r, idx = row[chosen], ix[chosen]
            owner[r] = self.owner[idx]
            distance[r] = dis[chosen]
            offset[r] = off[chosen]
            s[r] = self.s[idx] + f[chosen] * self.length[idx]
            tangent[r] = self.v[idx] / self.length[idx, None]
            tie[row[eq & (self.owner[ix] != owner[row])]] = True
        distance[best == total] = np.nan
        best[best == total] = -1
        return {
            "branch": owner,
            "segment": best,
            "distance": SimArray(distance, "kpc"),
            "s": SimArray(s, "kpc"),
            "offset": SimArray(offset, "kpc"),
            "closest": SimArray(points - offset, "kpc"),
            "tangent": tangent,
            "tie": tie,
        }


def filament_distance(skeleton: _Graph, points: Any, *, branch: int | None = None, to: str = "spine") -> dict[str, Any]:
    """Return exact distances and signed offsets to the closest filament segments or landmarks.

    Parameters
    ----------
    skeleton : mapping
        Measured or supplied filament graph.
    points : array-like
        Query positions (..., D) in graph axis order, bare kpc.
    branch : int, optional
        Restrict to a single branch, default all.
    to : {"spine", "node", "saddle", "junction", "endpoint", "vertex"}
        Project onto segments or select vertices by label or degree.
        Node requires an explicit density maximum.

    Returns
    -------
    dict
        Distance, arc length s, closest point and query minus closest point
        in kpc. Also includes branch and segment indices, unit tangent and
        a tie flag for equal-distance branches. Absent segments give NaN
        coordinates and indices of -1. Landmark queries return vertex,
        tie, distance, offset and closest with the same missing convention.

    See Also
    --------
    filament_frame : Evaluate the geometry as a function of arc length.

    Notes
    -----
    Orthogonal projection is clamped at both ends. Periodic projections
    return the closest image to each query. The earliest branch and then
    earliest link in traversal order win roundoff ties. The segment index
    counts links within the queried set in traversal order.

    Examples
    --------
    >>> from pynbodyext.properties import filament_graph, filament_distance
    >>> g = filament_graph([[0, 0], [4, 0]], [[0, 1]])
    >>> assert float(filament_distance(g, [1, 2])["distance"]) == 2
    """
    q = lengths_in_kpc(points)
    d = len(skeleton["axes"])
    if q.shape[-1:] != (d,):
        raise ValueError("Supply points with the same spatial dimensions as the graph.")
    x = q.reshape(-1, d)
    result = _Segments(skeleton, branch).query(x) if to == "spine" else _landmarks(skeleton, x, branch, to)
    return {k: v.reshape(q.shape[:-1] + v.shape[1:]) for k, v in result.items()}
