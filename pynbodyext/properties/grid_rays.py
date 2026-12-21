"""Ordered chords and finite-depth projections of piecewise constant Cartesian cells."""

from collections.abc import Callable, Mapping, Sequence
from typing import Any, NamedTuple

import numpy as np
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.calculate import PostprocessorBase
from pynbodyext.calculate.params.fields import record_init_value

from ._gas import _boundaries
from ._neighbourhood import check_integer
from .columns import _scalar
from .fields import _lengths
from .surfaces import _axes
from .winds import _unit_vector

__all__ = ["GridRay", "OffAxisProjection", "grid_ray", "off_axis_projection", "ray_transfer"]

_Grid = Mapping[str, Any]
_RAY_BATCH_SIZE = 4096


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
        # Prepared fields are read-only inputs to tracers and samplers.
        result[name] = SimArray(raw, data.units if units.has_unit(data) else "1", copy=False)
    return result


def _freeze(node: Any, **params: Any) -> None:
    for key, raw in params.items():
        value = raw
        if isinstance(value, (np.ndarray, list)):
            value = np.asarray(value).tolist()
            if isinstance(value, list):
                value = tuple(value)
        setattr(node, key, value)
        record_init_value(node, key, value)


class _Chords(NamedTuple):
    indices: np.ndarray
    entry: np.ndarray
    exit: np.ndarray
    depth: np.ndarray
    length: np.ndarray
    distance: float


def _intersections(edge: np.ndarray, a: float, b: float, periodic: bool) -> np.ndarray:
    if a == b:
        return np.empty(0)
    if periodic:
        width = edge[-1] - edge[0]
        low = int(np.floor((min(a, b) - edge[0]) / width))
        high = int(np.floor((max(a, b) - edge[0]) / width))
        # Include the left face of each periodic image exactly once.
        edge = (edge[:-1] + width * np.arange(low, high + 1)[:, None]).ravel()
    t = (edge - a) / (b - a)
    return t[(t > 0) & (t < 1)]


def _chords(grid: _Grid, start: np.ndarray, end: np.ndarray) -> _Chords:
    delta = end - start
    distance = float(np.linalg.norm(delta))
    if not 0 < distance < np.inf:
        raise ValueError("Ray endpoints must be distinct and finite.")
    order = ["xyz".index(a) for a in grid["axes"]]
    edges = grid["edges"]
    periodic = grid["periodic"]
    cuts = [_intersections(e, start[i], end[i], periodic) for e, i in zip(edges, order, strict=True)]
    t = np.sort(np.concatenate(([0.0, 1.0], *cuts)))
    # Coalesce multiple hits on the same corner to floating-point precision.
    t = t[np.r_[True, np.diff(t) > 8 * np.finfo(float).eps]]
    t[-1] = 1.0
    mid = (t[:-1] + t[1:]) / 2
    keep = np.ones(len(mid), dtype=bool)
    indices = []
    for e, i, right in zip(edges, order, grid["include_rightmost"], strict=True):
        x = start[i] + mid * delta[i]
        if periodic:
            x = e[0] + (x - e[0]) % (e[-1] - e[0])
        else:
            keep &= (x >= e[0]) & ((x <= e[-1]) if right else (x < e[-1]))
        indices.append(np.minimum(np.searchsorted(e, x, side="right") - 1, len(e) - 2))
    points = start + t[:, None] * delta
    return _Chords(
        np.column_stack(indices)[keep],
        points[:-1][keep],
        points[1:][keep],
        mid[keep] * distance,
        np.diff(t)[keep] * distance,
        distance,
    )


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
    total = w[usable].sum()
    mean = np.average(x[usable], weights=w[usable]) if total else np.nan
    variance = np.average((x[usable] - mean) ** 2, weights=w[usable]) if total else np.nan
    return {
        "geometric_length": c.length.sum(),
        "valid_length": length.sum(),
        "coverage": length.sum() / c.distance,
        "integral": length @ x if x.size else np.nan,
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
    if weight is not None and np.fmin.reduce(np.asarray(weight), axis=None) < 0:
        raise ValueError("Weight values must be nonnegative.")
    return source, source[field], weight


def grid_ray(
    grid: _Grid, start: Any, end: Any, *, field: str = "values", weight_field: str | None = None
) -> dict[str, Any]:
    """Trace a finite segment with ordered, positive cell chords.

    Use a single grid or a mapping of aligned grid products. Each named
    product supplies its same-named column if present, otherwise values.
    Use physical xyz endpoints (bare kpc). Positions are unwrapped, indices
    follow grid axis order. Periodic rays follow the specified displacement,
    including multiple crossings. Each cell contributes its value times
    traversed length to integral. Coverage divides finite field length by
    the requested length. The first maximum wins ties and peak_depth is its
    chord midpoint from start. No data gives NaN statistics. Optional positive
    finite weights affect only the mean, central variance and weight_integral.
    """
    source, data, weight = _sources(grid, field, weight_field)
    c = _chords(source, _point(start), _point(end))
    stats = _stats(c, data, weight)
    v = np.asarray(data)[tuple(c.indices.T)]
    return dict(
        indices=c.indices,
        axes=source["axes"],
        entry=SimArray(c.entry, "kpc"),
        exit=SimArray(c.exit, "kpc"),
        length=SimArray(c.length, "kpc"),
        depth=SimArray(c.depth, "kpc"),
        distance=SimArray(c.distance, "kpc"),
        values=SimArray(v, data.units),
        valid=np.isfinite(v),
        **{k: SimArray(stats[k], u) for k, u in _units(data, weight).items()},
    )


def ray_transfer(
    grid: _Grid,
    start: Any,
    end: Any,
    *,
    emissivity_field: str = "emissivity",
    opacity_field: str = "opacity",
    incident: Any = None,
) -> dict[str, Any]:
    """Solve dI/ds = j - alpha I from start to end, without scattering.

    Supply j in intensity per length and nonnegative alpha in inverse
    length. Incident intensity defaults to zero. Outside the grid is vacuum.
    A missing in-grid layer invalidates the result. No cosmological factors
    or angular normalization are applied.
    """
    src = _prepare(grid, emissivity_field, (opacity_field,))
    c = _chords(src, _point(start), _point(end))
    j = src[emissivity_field]
    idx = tuple(c.indices.T)
    emission = np.asarray(j)[idx]
    opacity = src[opacity_field]
    alpha = np.asarray(opacity)[idx] * opacity.units.ratio("kpc^-1")
    if j.units.is_dimensionless() or np.any(alpha < 0) or np.any(emission < 0):
        raise ValueError("Supply physical nonnegative emission and opacity.")
    unit = j.units * units.kpc
    intensity = 0.0 if incident is None else _scalar(incident, unit, "incident")
    if intensity < 0:
        raise ValueError("Incident intensity must be nonnegative.")
    valid = np.isfinite(alpha) & np.isfinite(emission)
    tau = alpha * c.length
    if valid.all():
        for loss, source, path in zip(tau, emission, c.length, strict=True):
            intensity = intensity * np.exp(-loss) + source * path * (-np.expm1(-loss) / loss if loss else 1.0)
    else:
        intensity = np.nan
    return {
        "intensity": SimArray(intensity, unit),
        "optical_depth": SimArray(tau.sum(), "1"),
        "coverage": SimArray(c.length[valid].sum() / c.distance, "1"),
    }


def _camera(normal: Any, north: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    axis = _unit_vector(normal)
    if north is None:
        north = [0.0, 1.0, 0.0] if abs(axis[1]) < 0.999 else [0.0, 0.0, 1.0]
    horizontal = np.cross(_unit_vector(north), axis)
    if np.linalg.norm(horizontal) < 1e-12:
        raise ValueError("North must be distinct from the viewing axis.")
    horizontal = _unit_vector(horizontal)
    return axis, horizontal, np.cross(axis, horizontal)


def _pixels(width: Any, resolution: Any) -> tuple[np.ndarray, np.ndarray]:
    w = _lengths(width) if not isinstance(width, str) else np.asarray(_scalar(width, "kpc", "width"))
    size = np.asarray(resolution)
    if w.ndim == 0:
        w = np.repeat(w, 2)
    if size.ndim == 0:
        size = np.repeat(size, 2)
    if w.shape != (2,) or size.shape != (2,) or np.any(w <= 0):
        raise ValueError("Supply positive width and resolution as scalars or pairs.")
    for n in size:
        check_integer(n, "resolution")
    return np.linspace(-w[0] / 2, w[0] / 2, size[0] + 1), np.linspace(-w[1] / 2, w[1] / 2, size[1] + 1)


def _native_projection() -> Callable[..., dict[str, np.ndarray] | None] | None:
    """Older wheels and installations without C++ keep the scalar ray path."""
    try:
        from pynbodyext import _native
    except ImportError:
        return None
    return getattr(_native, "grid_projection", None)


def _project_rays(
    source: _Grid,
    data: np.ndarray,
    weight: np.ndarray | None,
    start: np.ndarray,
    end: np.ndarray,
    length_scale: float = 1.0,
    output: dict[str, np.ndarray] | None = None,
) -> dict[str, np.ndarray] | None:
    """Reduce a batch of xyz segments on a prepared grid, scaling each chord before summing."""
    kernel = _native_projection()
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
    if output is None:
        batch = kernel(*args)
    else:
        from pynbodyext import _native

        if getattr(_native, "grid_projection_into", False):
            batch = kernel(*args, output)
        else:
            # Legacy builds allocate each batch. Copy only for that interface.
            batch = kernel(*args)
            if batch is not None:
                for key, dest in output.items():
                    dest[:] = batch[key]
                    batch[key] = dest
    if batch is not None:
        # Reproduce the ordered dot product for strongly cancelling signed fields.
        for row in batch.pop("_replay", ()):
            c = _chords(source, start[row], end[row])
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
) -> dict[str, np.ndarray]:
    batch = _project_rays(source, data, weight, start, end, output=output)
    if batch is None:
        batch = output if output is not None else {k: np.empty(len(start)) for k in _units(data, weight)}
        replay = np.arange(len(start))
    else:
        # The variance changes quadratically with a rounding error in the
        # weighted mean. Retain NumPy's summation order if a few dozen ulps
        # of mean could affect variance at 1e-14 (absolute or relative).
        error = (64 * np.finfo(float).eps) * np.abs(batch["mean"])
        replay = np.flatnonzero(error > 1e-7 * np.maximum(1.0, np.sqrt(batch["variance"])))
    for row in replay:
        for key, value in _stats(_chords(source, start[row], end[row]), data, weight).items():
            batch[key][row] = value
    return batch


def off_axis_projection(
    grid: _Grid,
    center: Any,
    normal: Any,
    width: Any,
    depth: Any,
    resolution: Any,
    *,
    north: Any = None,
    field: str = "values",
    weight_field: str | None = None,
) -> dict[str, Any]:
    """Shoot parallel finite rays through pixel centers along normal.

    Supply xyz center, width (scalar or pair), positive depth and resolution
    (scalar or pair). Bare lengths are in kpc. North projects onto the
    vertical axis. Maps use horizontal, vertical bin order. For a finite
    thickness slice use mean. See grid_ray for statistic definitions.
    """
    source, data, weight = _sources(grid, field, weight_field)
    center = _point(center)
    axis, x, y = _camera(normal, north)
    depth = _scalar(depth, "kpc", "depth")
    if depth <= 0:
        raise ValueError("depth must be positive.")
    a, b = _pixels(width, resolution)
    shape = (len(a) - 1, len(b) - 1)
    u = _units(data, weight)
    count = shape[0] * shape[1]
    maps = {k: np.empty(count) for k in u} if count > _RAY_BATCH_SIZE else {}
    half = depth * axis / 2
    for first in range(0, count, _RAY_BATCH_SIZE):
        stop = min(first + _RAY_BATCH_SIZE, count)
        i, j = np.divmod(np.arange(first, stop), shape[1])
        pos = center + x * ((a[i] + a[i + 1]) / 2)[:, None] + y * ((b[j] + b[j + 1]) / 2)[:, None]
        if not maps:
            maps = _image_batch(source, data, weight, pos - half, pos + half)
            break
        output = {k: values[first:stop] for k, values in maps.items()}
        _image_batch(source, data, weight, pos - half, pos + half, output)
    return dict(
        axes=("horizontal", "vertical"),
        edges=(SimArray(a, "kpc"), SimArray(b, "kpc")),
        center=SimArray(center.copy(), "kpc"),
        normal=axis,
        horizontal=x,
        vertical=y,
        depth=SimArray(depth, "kpc"),
        **{key: SimArray(values.reshape(shape), u[key], copy=False) for key, values in maps.items()},
    )


@PostprocessorBase.dataclass
class GridRay(PostprocessorBase[dict[str, Any]]):
    """Trace a grid_ray through a deposited field or a Pipeline of aligned grids."""

    signature_name = "pynbodyext.properties.GridRay"
    start: Any
    end: Any
    field: str = "values"
    weight_field: str | None = None

    def __post_init__(self) -> None:
        _freeze(self, start=_point(self.start), end=_point(self.end))

    def process(self, value: _Grid) -> dict[str, Any]:
        return grid_ray(value, self.start, self.end, field=self.field, weight_field=self.weight_field)


@PostprocessorBase.dataclass
class OffAxisProjection(PostprocessorBase[dict[str, Any]]):
    """Reduce finite rays from a deposited field or a Pipeline of aligned grids."""

    signature_name = "pynbodyext.properties.OffAxisProjection"
    center: Any
    normal: Any
    width: Any
    depth: Any
    resolution: Any
    north: Any = None
    field: str = "values"
    weight_field: str | None = None

    def __post_init__(self) -> None:
        width = self.width if isinstance(self.width, str) else _lengths(self.width)
        _freeze(
            self,
            center=_point(self.center),
            normal=self.normal,
            width=width,
            depth=_scalar(self.depth, "kpc", "depth"),
            resolution=self.resolution,
            north=self.north,
        )

    def process(self, value: _Grid) -> dict[str, Any]:
        return off_axis_projection(
            value,
            self.center,
            self.normal,
            self.width,
            self.depth,
            self.resolution,
            north=self.north,
            field=self.field,
            weight_field=self.weight_field,
        )
