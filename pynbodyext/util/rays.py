"""Cartesian cell chords and projection statistics shared by measurements and rendering."""

import re
from bisect import bisect_right
from collections.abc import Callable, Mapping, Sequence
from fractions import Fraction
from math import fsum
from typing import Any, NamedTuple

import numpy as np
from pynbody import units
from pynbody.array import SimArray

from .arrays import has_negative_weight, increasing_edges as _boundaries, lengths_in_kpc as _lengths, wrap_axis
from .camera import Camera

_Grid = Mapping[str, Any]
_XYZ = ("x", "y", "z")
_RAY_BATCH_SIZE = 4096

PROJECTION_ALIASES = {
    "disp": "std",
    "dispersion": "std",
    "min": "minimum",
    "max": "maximum",
    "med": "p50",
    "median": "p50",
}
WEIGHTED_PROJECTIONS = ("mean", "variance", "std", "weight_integral", "rms", "skewness")
UNWEIGHTED_PROJECTIONS = ("integral", "coverage", "minimum", "maximum", "peak_depth")


def projection_fields(
    projections: Sequence[tuple[str, str, str, str | None]],
    vectors: Mapping[str, tuple[str, str, str]],
    extras: Sequence[str] = (),
) -> tuple[str, ...]:
    """Resolve selected camera components to physical input columns in first-use order."""
    names: dict[str, None] = {}
    for _, _, key, weight in projections:
        for field in vectors[key] if key in vectors else (key,):
            names[field] = None
        if weight is not None:
            names[weight] = None
    return tuple(dict.fromkeys((*names, *extras)))


def projection_statistic(token: str, weight: str | None = None) -> str:
    """Validate a public projection and normalize its reduction token."""
    if not isinstance(token, str) or (weight is not None and (not isinstance(weight, str) or not weight.strip())):
        raise ValueError("Supply a statistic and an optional nonempty weight name.")
    mode = PROJECTION_ALIASES.get(token.lower(), token.lower())
    if mode in UNWEIGHTED_PROJECTIONS:
        if weight is not None:
            raise ValueError(f"{mode} does not accept a weight.")
        return mode
    if mode in WEIGHTED_PROJECTIONS:
        return mode
    match = re.fullmatch(r"(?:p|icdf)([0-9]{1,3})(?:\.([0-9]+))?", mode)
    if match:
        whole = int(match[1])
        decimals = (match[2] or "").rstrip("0")
        if whole < 100 or (whole == 100 and not decimals):
            return f"p{whole}" + (f".{decimals}" if decimals else "")
    raise ValueError(
        f"Unknown projection statistic {token!r}. Choose a moment such as mean, a percentile or a path operation."
    )


def _axes(grid: Mapping[str, Any]) -> tuple[str, ...]:
    names = tuple(grid["axes"])
    if len(names) != 3 or set(names) != set(_XYZ):
        raise ValueError("Expected three Cartesian grid axes.")
    return names


def _point(value: Any) -> np.ndarray:
    point = _lengths(value)
    if point.shape != (3,):
        raise ValueError("Supply a single xyz position.")
    return point


def _geometry(grid: _Grid) -> tuple[Any, ...]:
    axes = _axes(grid)
    edges = tuple(_boundaries(_lengths(e), "grid edges") for e in grid["edges"])
    include = tuple(grid.get("include_rightmost", (True,) * 3))
    periodic = grid.get("periodic", False)
    if (
        len(edges) != 3
        or any(len(e) < 2 for e in edges)
        or len(include) != 3
        or not all(isinstance(b, (bool, np.bool_)) for b in (*include, periodic))
    ):
        raise ValueError("Supply three edge arrays and Boolean boundary flags.")
    return axes, edges, include, periodic


def _prepare(grid: _Grid, field: str, extras: Sequence[str], *, vector: bool = False) -> dict[str, Any]:
    """Accept one grid or a Pipeline of aligned deposits, keyed by the requested names."""
    if isinstance(extras, str):
        raise ValueError("Use a sequence of field names.")
    names = (field, *extras)
    if any(not isinstance(k, str) or not k for k in names) or len(set(names)) != len(names):
        raise ValueError("Use distinct nonempty field names.")
    single = "axes" in grid
    axes, edges, include, periodic = _geometry(grid if single else grid[field])
    result: dict[str, Any] = {"axes": axes, "edges": edges, "include_rightmost": include, "periodic": periodic}
    shape = tuple(len(e) - 1 for e in edges)
    for name in names:
        if name in result:
            raise ValueError("Field names cannot replace grid geometry.")
        if single:
            data = grid[name]
        else:
            src = grid[name]
            a, e, r, p = _geometry(src)
            if (
                a != axes
                or p != periodic
                or r != include
                or any(not np.array_equal(u, v) for u, v in zip(e, edges, strict=True))
            ):
                raise ValueError("Supply aligned grids with the same axes, edges and boundary flags.")
            # A mass deposit exposes both the extensive values and a density.
            data = src[name] if name in src else src["values"]
        expected = (*shape, 3) if vector and name == field else shape
        raw = np.asarray(data)
        if raw.shape != expected or raw.dtype.kind not in "iuf":
            raise ValueError(f"Expected real {name} values of shape {expected}.")
        if np.ma.isMaskedArray(data):
            raw = np.where(np.ma.getmaskarray(data), np.nan, raw)
            if not units.has_unit(data):
                data = data.data
        # Prepared fields are read-only inputs to tracers and samplers.
        result[name] = SimArray(raw, data.units if units.has_unit(data) else "1", copy=False)
    return result


class _Chords(NamedTuple):
    indices: np.ndarray
    entry: np.ndarray
    exit: np.ndarray
    depth: np.ndarray
    length: np.ndarray
    distance: float


def _faces(edge: np.ndarray, a: float, b: float, periodic: bool) -> np.ndarray:
    if a == b:
        return np.empty(0)
    edge = np.asarray(edge)
    if periodic:
        width = edge[-1] - edge[0]
        low = int(np.floor((min(a, b) - edge[0]) / width))
        high = int(np.floor((max(a, b) - edge[0]) / width))
        # Include the left face of each periodic image exactly once.
        edge = (edge[:-1] + width * np.arange(low, high + 1)[:, None]).ravel()
    return edge[(edge > min(a, b)) & (edge < max(a, b))]


def _bin_axis(x: np.ndarray, e: np.ndarray, periodic: bool, right: bool, keep: np.ndarray) -> np.ndarray:
    if periodic:
        wrap_axis(x, e)
    else:
        keep &= (x >= e[0]) & ((x <= e[-1]) if right else (x < e[-1]))
    return np.minimum(np.searchsorted(e, x, side="right") - 1, len(e) - 2)


def _exact_chords(
    grid: _Grid, start: np.ndarray, end: np.ndarray, order: list[int], faces: list[np.ndarray], distance: float
) -> _Chords:
    """Resolve uncertain intersections from the input doubles, including the midpoint cell."""
    origin = [Fraction(float(x)) for x in start]
    delta = [Fraction(float(x)) - a for x, a in zip(end, origin, strict=True)]
    cuts = {Fraction(0), Fraction(1)}
    for values, i in zip(faces, order, strict=True):
        cuts.update((Fraction(float(x)) - origin[i]) / delta[i] for x in values)
    edges = [list(map(float, axis)) for axis in grid["edges"]]
    ordered = sorted(cuts)
    rows, entries, exits, depths, lengths = [], [], [], [], []
    for left, right in zip(ordered[:-1], ordered[1:], strict=True):
        mid = (left + right) / 2
        cell = []
        for axis, i, closed in zip(edges, order, grid["include_rightmost"], strict=True):
            x = origin[i] + mid * delta[i]
            if grid["periodic"]:
                lo = Fraction(axis[0])
                x = lo + (x - lo) % (Fraction(axis[-1]) - lo)
            elif x < axis[0] or x > axis[-1] or (x == axis[-1] and not closed):
                break
            cell.append(min(bisect_right(axis, x) - 1, len(axis) - 2))
        else:
            rows.append(cell)
            entries.append([float(a + left * d) for a, d in zip(origin, delta, strict=True)])
            exits.append([float(a + right * d) for a, d in zip(origin, delta, strict=True)])
            depths.append(float(mid) * distance)
            lengths.append(float(right - left) * distance)
    return _Chords(
        np.asarray(rows, dtype=np.intp).reshape(-1, 3),
        np.asarray(entries).reshape(-1, 3),
        np.asarray(exits).reshape(-1, 3),
        np.asarray(depths),
        np.asarray(lengths),
        distance,
    )


def _chords(grid: _Grid, start: np.ndarray, end: np.ndarray) -> _Chords:
    delta = end - start
    distance = float(np.linalg.norm(delta))
    if not 0 < distance < np.inf:
        raise ValueError("Ray endpoints must be distinct and finite.")
    order = ["xyz".index(a) for a in grid["axes"]]
    edges = grid["edges"]
    periodic = grid["periodic"]
    faces = [_faces(e, start[i], end[i], periodic) for e, i in zip(edges, order, strict=True)]
    cuts = [(f - start[i]) / delta[i] for f, i in zip(faces, order, strict=True) if len(f)]
    t = np.sort(np.concatenate(([0.0, 1.0], *cuts)))
    # Avoid losing over half the significant bits of a short chord when
    # subtracting rounded times. Never merge events by their proximity.
    if np.any(np.diff(t) <= np.sqrt(np.finfo(float).eps)):
        return _exact_chords(grid, start, end, order, faces, distance)
    mid = (t[:-1] + t[1:]) / 2
    points = start + t[:, None] * delta
    keep = np.ones(len(mid), dtype=bool)
    indices = []
    for e, i, right in zip(edges, order, grid["include_rightmost"], strict=True):
        x = start[i] + mid * delta[i]
        # A half-open cell can be one ULP wide. Keep rounded upper
        # endpoints on the interior side in either traversal direction.
        if delta[i] != 0:
            axis = points[:, i]
            lo, hi = (axis[:-1], axis[1:]) if delta[i] > 0 else (axis[1:], axis[:-1])
            np.nextafter(x, lo, out=x, where=x == hi)
        indices.append(_bin_axis(x, e, periodic, right, keep))
    return _Chords(
        np.column_stack(indices)[keep],
        points[:-1][keep],
        points[1:][keep],
        mid[keep] * distance,
        np.diff(t)[keep] * distance,
        distance,
    )


def grid_camera_frame(source: _Grid, camera: Camera) -> tuple[_Grid, Camera]:
    """Construct inclined slab rays relative to the centre before rounding endpoints."""
    if camera.projection != "orthographic" or np.count_nonzero(camera.normal) <= 1 or not np.any(camera.center):
        return source, camera
    edges = []
    for name, axis in zip(source["axes"], source["edges"], strict=True):
        centre = camera.center["xyz".index(name)]
        relative = np.asarray(axis) - centre
        # Do not lose a thin cell or change a periodic span by translating it.
        if not np.isfinite(relative).all() or np.any(relative[1:] <= relative[:-1]):
            return source, camera
        if source["periodic"] and relative[-1] - relative[0] != axis[-1] - axis[0]:
            return source, camera
        edges.append(relative)
    local = Camera.from_dict({**camera.to_dict(), "center": (0.0, 0.0, 0.0)})
    return {**source, "edges": tuple(edges)}, local


def _segments(
    grid: _Grid, camera: Camera, first: int, stop: int
) -> tuple[tuple[np.ndarray, ...], np.ndarray, np.ndarray, np.ndarray]:
    """Gather indices and lengths for a nonempty batch of ordered rays."""
    start, end = camera.rays(first, stop)
    if camera.projection == "orthographic" and np.count_nonzero(camera.normal) == 1:
        # Parallel to a spatial axis: all in-bounds pixels have identical depth
        # crossings. Trace one interior ray, then broadcast only its segment IDs.
        axis = int(np.argmax(np.abs(camera.normal)))
        dim = grid["axes"].index("xyz"[axis])
        keep = np.ones(len(start), dtype=bool)
        a, b = start[0].copy(), end[0].copy()
        columns: dict[int, np.ndarray] = {}
        for k, name in enumerate(grid["axes"]):
            if k == dim:
                continue
            i = "xyz".index(name)
            edges = grid["edges"][k]
            a[i] = b[i] = edges[0]
            columns[k] = _bin_axis(start[:, i], edges, grid["periodic"], grid["include_rightmost"][k], keep)
        hit = _chords(grid, a, b)
        n = len(hit.length)
        rows = int(keep.sum())
        idx = tuple(np.tile(hit.indices[:, k], rows) if k == dim else np.repeat(columns[k][keep], n) for k in range(3))
        return idx, np.tile(hit.length, rows), np.r_[0, np.cumsum(keep) * n], np.full(len(start), hit.distance)

    indices, lengths = [], []
    offsets = np.zeros(len(start) + 1, dtype=np.intp)
    distances = np.empty(len(start))
    for i, (a, b) in enumerate(zip(start, end, strict=True)):
        chord = _chords(grid, a, b)
        indices.append(chord.indices)
        lengths.append(chord.length)
        offsets[i + 1] = offsets[i] + len(chord.length)
        distances[i] = chord.distance
    return tuple(np.concatenate(indices).T), np.concatenate(lengths), offsets, distances


def ray_sum(path: np.ndarray, values: np.ndarray, *, mean: bool = False) -> float:
    """Integrate one scalar field over aligned positive chord lengths.

    Supply one-dimensional numeric arrays in a common coordinate frame.
    The result is the sum of the signed products, divided by the total
    path for a mean. An empty ray has no measurement and returns NaN.
    """
    if path.ndim != 1 or path.shape != values.shape:
        raise ValueError("Supply one scalar per chord.")
    if not np.all(np.isfinite(path) & (path > 0)):
        raise ValueError("Supply finite positive chord lengths.")
    if not len(values):
        return np.nan
    terms = path * values
    try:
        total = fsum(terms)
        return total / fsum(path) if mean else total
    except (OverflowError, ValueError):
        # Keep NumPy's nonfinite result for products outside the float range.
        return float(np.average(values, weights=path) if mean else np.sum(terms))


def _stats(c: _Chords, data: np.ndarray, weight: np.ndarray | None) -> dict[str, float]:
    index = tuple(c.indices.T)
    v = np.asarray(data)[index].astype(float, copy=False)
    valid = np.isfinite(v)
    length = c.length[valid]
    x = v[valid]
    w = length.copy()
    if weight is not None:
        w *= np.asarray(weight)[index][valid]
    usable = np.isfinite(w) & (w > 0)
    weights = w[usable]
    total = weights.sum()
    mean = variance = np.nan
    if total:
        values = x[usable]
        mean = ray_sum(weights, values, mean=True)
        # The mean may round to one of two adjacent floats. Center before
        # averaging so this rounding does not masquerade as dispersion.
        residual = values - values[np.argmax(weights)]
        residual -= np.average(residual, weights=weights)
        variance = np.average(residual**2, weights=weights)
    return {
        "geometric_length": c.length.sum(),
        "valid_length": length.sum(),
        "coverage": length.sum() / c.distance,
        "integral": ray_sum(length, x),
        "mean": mean,
        "variance": variance,
        "weight_integral": total,
        "maximum": x.max() if x.size else np.nan,
        "peak_depth": c.depth[valid][x.argmax()] if x.size else np.nan,
    }


def _units(data: SimArray, weight: SimArray | None) -> dict[str, Any]:
    u = data.units
    return {
        "geometric_length": units.kpc,
        "valid_length": units.kpc,
        "coverage": "1",
        "integral": u * units.kpc,
        "mean": u,
        "variance": u**2,
        "weight_integral": units.kpc if weight is None else weight.units * units.kpc,
        "maximum": u,
        "peak_depth": units.kpc,
    }


def _sources(grid: _Grid, field: str, weight_field: str | None) -> tuple[_Grid, SimArray, SimArray | None]:
    source = _prepare(grid, field, () if weight_field is None or weight_field == field else (weight_field,))
    weight = source[weight_field] if weight_field is not None else None
    if weight is not None and has_negative_weight(weight):
        raise ValueError("Weight values must be nonnegative.")
    return source, source[field], weight


def _native_projection() -> Callable[..., dict[str, np.ndarray] | None] | None:
    """Use scalar ray tracing when the native projection is unavailable."""
    from .deps import _native_symbol

    return _native_symbol("grid_projection")


def _project_rays(
    source: _Grid,
    data: np.ndarray,
    weight: np.ndarray | None,
    start: np.ndarray,
    end: np.ndarray,
    length_scale: float = 1.0,
    output: dict[str, np.ndarray] | None = None,
    *,
    kernel: Callable[..., Any] | None,
    trace: Callable[[_Grid, np.ndarray, np.ndarray], _Chords] = _chords,
) -> dict[str, np.ndarray] | None:
    """Reduce a batch of xyz segments on a prepared grid, scaling each chord before summing."""
    if kernel is None:
        return None
    order = tuple("xyz".index(a) for a in source["axes"])
    args = (
        source["edges"],
        order,
        source["include_rightmost"],
        source["periodic"],
        data,
        weight,
        start,
        end,
        length_scale,
    )
    batch = kernel(*args) if output is None else kernel(*args, output)
    if batch is not None:
        # Recompute strongly cancelling signed fields with compensated sums.
        for row in batch.pop("_replay", ()):
            c = trace(source, start[row], end[row])
            if length_scale != 1.0:
                c = c._replace(
                    depth=c.depth * length_scale, length=c.length * length_scale, distance=c.distance * length_scale
                )
            for key, value in _stats(c, data, weight).items():
                batch[key][row] = value
    return batch


def _image_batch(
    source: _Grid,
    data: SimArray,
    weight: SimArray | None,
    start: np.ndarray,
    end: np.ndarray,
    output: dict[str, np.ndarray] | None = None,
    *,
    kernel: Callable[..., Any] | None,
    trace: Callable[[_Grid, np.ndarray, np.ndarray], _Chords] = _chords,
) -> dict[str, np.ndarray]:
    batch = _project_rays(source, data, weight, start, end, output=output, kernel=kernel, trace=trace)
    if batch is not None:
        return batch
    batch = output if output is not None else {k: np.empty(len(start)) for k in _units(data, weight)}
    for row in range(len(start)):
        for key, value in _stats(trace(source, start[row], end[row]), data, weight).items():
            batch[key][row] = value
    return batch


def project_grid(
    grid: _Grid, camera: Camera, *, field: str = "values", weight_field: str | None = None
) -> dict[str, Any]:
    """Compute the finite-ray statistics of one scalar field in horizontal, vertical order.

    Parameters
    ----------
    grid : mapping
        Scalar cell values, axis labels and monotonically increasing edges in kpc.
    camera : Camera
        Finite detector and ray geometry in the same physical frame.
    field : str, optional
        Scalar grid key, default "values".
    weight_field : str, optional
        Aligned nonnegative field for weighted ray statistics.

    Returns
    -------
    dict
        Camera metadata and SimArray maps in horizontal, vertical order.
        Lengths are kpc. The integral carries field units times kpc.

    See Also
    --------
    Camera : Set the detector resolution and depth.
    pynbodyext.calculate.ProjectionImage : Convert one map to row, column order.

    Notes
    -----
    For intersected lengths l_i and piecewise constant values f_i, the
    line integral is sum(l_i f_i). The mean weights each valid segment
    by l_i times its optional weight. Inspect coverage and valid_length
    before interpreting a partial ray. This is a centre-ray estimate.

    Examples
    --------
    >>> import numpy as np
    >>> from pynbody.array import SimArray
    >>> from pynbodyext.properties import Camera, project_grid
    >>> grid = dict(axes=("x", "y", "z"), edges=([0, 1], [0, 1], [0, 2]), values=SimArray([[[3.0]]], "K"))
    >>> cam = Camera([0.5, 0.5, 1], [0, 0, 1], 1, 2, 1)
    >>> np.testing.assert_allclose(project_grid(grid, cam)["integral"], [[6]])
    """
    return _project_grid(grid, camera, field, weight_field, _RAY_BATCH_SIZE, _native_projection())


def _project_grid(
    grid: _Grid,
    camera: Camera,
    field: str,
    weight_field: str | None,
    batch_size: int,
    kernel: Callable[..., Any] | None,
    trace: Callable[[_Grid, np.ndarray, np.ndarray], _Chords] = _chords,
) -> dict[str, Any]:
    source, data, weight = _sources(grid, field, weight_field)
    source, local = grid_camera_frame(source, camera)
    shape = camera.resolution
    u = _units(data, weight)
    count = shape[0] * shape[1]
    maps = {k: np.empty(count) for k in u} if count > batch_size else {}
    for first in range(0, count, batch_size):
        stop = min(first + batch_size, count)
        start, end = local.rays(first, stop)
        if not maps:
            maps = _image_batch(source, data, weight, start, end, kernel=kernel, trace=trace)
            break
        output = {k: values[first:stop] for k, values in maps.items()}
        _image_batch(source, data, weight, start, end, output, kernel=kernel, trace=trace)
    metadata = camera.metadata()
    if camera.projection == "fisheye":
        excluded = ~metadata["valid_pixels"].ravel()
        for key, array in maps.items():
            array[excluded] = (
                0 if key in ("coverage", "valid_length", "geometric_length", "weight_integral") else np.nan
            )
    return {**metadata, **{key: SimArray(values.reshape(shape), u[key], copy=False) for key, values in maps.items()}}
