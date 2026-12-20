"""Conservative particle deposition and sampling on Cartesian grids and at arbitrary positions."""

from collections.abc import Iterator, Mapping
from itertools import product
from typing import Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap
from pynbody.sph.kernels import CubicSplineKernel
from scipy.spatial import cKDTree

from pynbodyext.calculate import BinNDResult, CalculatorBase, Param, PostprocessorBase, PropertyBase
from pynbodyext.calculate.bins._sph_geometry import SPATIAL
from pynbodyext.calculate.bins._sph_scatter import kernel_weights
from pynbodyext.calculate.params.fields import record_init_value

from ._gas import gas_scalar, gas_volume
from ._neighbourhood import _box_length, coordinates
from .observables import _edges_kpc
from .products import _unit_text

__all__ = ["ParticleDeposit", "sample_grid", "GridSample", "SPHSample"]

_Pairs = Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]
_BATCH = 131072


def _physical_unit(source: Any) -> Any:
    """Resolve cosmological factors before releasing the input snapshot."""
    a, h = source.dimensional_project(["a", "h", "m", "kg", "s", "K", "aform", "rad"])[:2]
    return source / (units.a**a * units.h**h)


def _read(sim: SimSnap, name: str, target: str | None, *, allow_missing: bool = False) -> tuple[np.ndarray, Any]:
    with sim.lazy_derive_off:
        array = sim[name]
    if array.shape[:1] != (len(sim),) or np.asarray(array).dtype.kind not in "iuf":
        raise ValueError(f"{name} must have one real scalar or array per particle.")
    source = array.units if units.has_unit(array) else units.Unit("1")
    if target is None:
        target = {"mass": "Msol", "rho": "Msol kpc^-3", "vel": "km s^-1", "pos": "kpc"}.get(name)
    unit = _physical_unit(source) if target is None else units.Unit(target)
    values = np.asarray(array, dtype=float) * source.ratio(unit, **sim.conversion_context())
    if not allow_missing and not np.isfinite(values).all():
        raise ValueError(f"{name} must be finite.")
    return values, unit


def _lengths(values: Any) -> np.ndarray:
    values = values.in_units("kpc") if units.has_unit(values) else values
    if np.asarray(values).dtype.kind not in "iuf" or not np.isfinite(values).all():
        raise ValueError("Positions and grid edges must be finite real lengths.")
    return np.asarray(values, dtype=float)


def _points(points: Any, dim: int) -> np.ndarray:
    xyz = _lengths(points)
    if xyz.shape[-1:] != (dim,):
        raise ValueError(f"points must have a last dimension of length {dim}.")
    return xyz


def _freeze_points(node: Any, *, preserve_units: bool = False) -> None:
    # Preserve actual coordinates in long, portable recipes.
    if not isinstance(node.points, np.ndarray):
        return
    if preserve_units and isinstance(node.points, SimArray) and units.has_unit(node.points):
        if node.point_units is not None:
            raise ValueError("Use point_units only for bare coordinates.")
        # Resolve cosmological factors only when the snapshot is known.
        node.point_units = _unit_text(node.points.units)
        node.points = np.asarray(node.points)
        record_init_value(node, "point_units", node.point_units)
    if node.points.size:
        node.points = _lengths(node.points).tolist()
    record_init_value(node, "points", node.points)


def _stencil(points: np.ndarray, edges: tuple[np.ndarray, ...], method: str, periodic: bool) -> _Pairs:
    """Adjoint weights for deposition and sampling, coordinates already in bounds."""
    if method not in ("ngp", "cic"):
        raise ValueError("Grid method must be 'ngp' or 'cic'.")
    strides = tuple(len(edge) - 1 for edge in edges)
    for start in range(0, len(points), _BATCH):
        rows = np.arange(start, min(start + _BATCH, len(points)))
        choices: list[tuple[tuple[np.ndarray, np.ndarray], ...]] = []
        for coord, edge in zip(points[rows].T, edges, strict=True):
            size = len(edge) - 1
            if method == "ngp" or size == 1:
                index = np.clip(np.searchsorted(edge, coord, side="right") - 1, 0, size - 1)
                choices.append(((index, np.ones(len(rows))),))
                continue
            centre = (edge[:-1] + edge[1:]) / 2
            length = edge[-1] - edge[0]
            extended = np.r_[centre[-1] - length, centre, centre[0] + length]
            i = np.searchsorted(extended, coord, side="right") - 1
            frac = (coord - extended[i]) / (extended[i + 1] - extended[i])
            if not periodic:
                frac = np.where(i == 0, 1.0, np.where(i == size, 0.0, frac))
            choices.append((((i - 1) % size, 1 - frac), (i % size, frac)))
        for corner in product(*choices):
            vertices, coefficients = zip(*corner, strict=True)
            weights = np.prod(coefficients, axis=0)
            use = weights > 0
            if use.any():
                yield rows[use], np.asarray(np.ravel_multi_index(vertices, strides))[use], weights[use]


def _kernel_pairs(pos: np.ndarray, h: np.ndarray, targets: np.ndarray, box: Any) -> _Pairs:
    """Find complete particle supports, bounding the number of live neighbour pairs."""
    if not len(pos) or not len(targets):
        return
    if box is not None:
        pos = (pos % box) % box
        targets = (targets % box) % box
    tree = cKDTree(targets, boxsize=box)
    counts = tree.query_ball_point(pos, 2 * h, return_length=True)
    active = np.flatnonzero(counts)
    sizes = counts[active]
    cumulative = np.cumsum(sizes)
    kernel = CubicSplineKernel()
    projected = kernel.projection() if pos.shape[1] == 2 else None
    first = 0
    while first < len(active):
        limit = cumulative[first] - sizes[first] + _BATCH
        last = max(first + 1, int(np.searchsorted(cumulative, limit, side="right")))
        source = active[first:last]
        row = np.repeat(source, sizes[first:last])
        dest = np.concatenate(tree.query_ball_point(pos[source], 2 * h[source])).astype(np.intp, copy=False)
        delta = pos[row] - targets[dest]
        if box is not None:
            delta -= box * np.rint(delta / box)
        d = np.linalg.norm(delta, axis=1)
        if projected is None:
            w = kernel.value(d / h[row], 1.0) / h[row] ** 3
        else:
            w = kernel_weights(d, h[row], projected)
        keep = w > 0
        yield row[keep], dest[keep], w[keep]
        first = last


def _sph_stencil(
    points: np.ndarray, h: np.ndarray, edges: tuple[np.ndarray, ...], measure: np.ndarray, periodic: bool
) -> _Pairs:
    """Normalize a centre quadrature separately for each source particle."""
    if len(edges) < 2:
        raise ValueError("SPH deposition needs two or three spatial axes.")
    grid = np.empty((*measure.shape, len(edges)))
    for i, centres in enumerate(np.ix_(*[(e[:-1] + e[1:]) / 2 for e in edges])):
        grid[..., i] = centres
    grid = grid.reshape(-1, len(edges))
    box = np.array([e[-1] - e[0] for e in edges]) if periodic else None
    resolved = np.zeros(len(points), dtype=bool)
    for row, dest, kernel in _kernel_pairs(points, h, grid, box):
        weight = kernel * measure.ravel()[dest]
        if len(row):
            offset = row[0]
            total = np.bincount(row - offset, weights=weight)
            resolved[row] = True
            yield row, dest, weight / total[row - offset]
    # A subcell kernel can miss every centre. Use the same point assignment
    # as CIC so its extensive quantity is still represented.
    missing = np.flatnonzero(~resolved)
    for row, dest, weight in _stencil(points[missing], edges, "cic", periodic):
        yield missing[row], dest, weight


def _scale(values: np.ndarray, weight: np.ndarray) -> np.ndarray:
    return values * weight.reshape((-1,) + (1,) * (values.ndim - 1))


def _accumulate(values: np.ndarray, pairs: _Pairs, n: int, weights: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    total = np.zeros((n, *values.shape[1:]))
    norm = np.zeros(n)
    for row, cell, fraction in pairs:
        factor = fraction if weights is None else fraction * weights[row]
        np.add.at(total, cell, _scale(values[row], factor))
        np.add.at(norm, cell, factor)
    if not np.isfinite(total).all() or not np.isfinite(norm).all():
        raise ValueError("Field sums must be finite.")
    return total, norm


def _mean(total: np.ndarray, norm: np.ndarray) -> np.ndarray:
    den = norm.reshape((-1,) + (1,) * (total.ndim - 1))
    return np.divide(total, den, out=np.full_like(total, np.nan), where=den > 0)


@PropertyBase.dataclass
class ParticleDeposit(PropertyBase[dict[str, Any]]):
    """Distribute particle quantities on one to three distinct Cartesian bin axes.

    Use method='ngp' to fill the containing bin or 'cic' to distribute
    linearly between cell centres, clamping at the outer centres. 'sph'
    uses a cubic spline of support 2h (projected on two axes), normalized
    per particle over the cells reached. Unresolved kernels fall back to
    CIC. Only particle centres selected by bins contribute to any method.
    With periodic=True the grid itself is the periodic box, using minimum
    image distances. For a physical SPH render with external contributions
    and no discrete renormalization use the existing bins.sph_render.

    Without weight_field, values contains sums, density divides these by
    the physical cell measure. With weight_field, values contains weighted
    means and weight gives their denominator. Empty means are NaN. Arrays
    follow bin order, followed by any particle field component dimensions.
    """

    signature_name = "pynbodyext.properties.ParticleDeposit"

    bins: Param[BinNDResult]
    field: str = "mass"
    method: str = Param.static(default="cic", kw_only=True)
    weight_field: str | None = Param.static(default=None, kw_only=True)
    field_units: str | None = Param.static(default=None, kw_only=True)
    smooth_field: str = Param.static(default="smooth", kw_only=True)
    periodic: bool = Param.static(default=False, kw_only=True)

    def __post_init__(self) -> None:
        if self.method not in ("ngp", "cic", "sph"):
            raise ValueError("method must be 'ngp', 'cic' or 'sph'.")
        if not isinstance(self.periodic, bool):
            raise ValueError("periodic must be a boolean.")
        if isinstance(self.bins, CalculatorBase) and self.bins.scope.transforms:
            raise ValueError("Apply transforms to ParticleDeposit or its Pipeline instead of bins.")

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, Any]:
        bins = params.bins
        if not isinstance(bins, BinNDResult) or bins.sim is not sim or bins.model.particle_bin is None:
            raise ValueError("bins must share the same particle view.")
        axes = tuple(axis.prop for axis in bins.axes)
        if len(set(axes)) != len(axes) or any(a not in SPATIAL for a in axes):
            raise ValueError("Use distinct Cartesian bin axes.")
        edges = tuple(_edges_kpc(sim, bins, i) for i in range(bins.ndim))
        measure = np.diff(edges[0])
        for edge in edges[1:]:
            measure = np.multiply.outer(measure, np.diff(edge))
        if not np.isfinite(measure).all() or np.any(measure <= 0):
            raise ValueError("Cell measures must be positive and finite.")
        values, unit = _read(sim, params.field, params.field_units)
        weights = None
        if params.weight_field is not None:
            weights, wunit = _read(sim, params.weight_field, None)
            if weights.ndim != 1 or np.any(weights < 0):
                raise ValueError("A weight field must consist of nonnegative scalars.")
        group = bins.model.particle_bin
        keep = np.ones(len(sim), dtype=bool) if params.periodic else group >= 0
        if params.method == "ngp" and not params.periodic:
            pairs = iter([(np.arange(keep.sum()), group[keep], np.ones(keep.sum()))])
        else:
            points = np.column_stack([gas_scalar(sim, key, "kpc", signed=True)[keep] for key in axes])
            if params.periodic:
                for col, edge in zip(points.T, edges, strict=True):
                    col[:] = (col - edge[0]) % (edge[-1] - edge[0]) + edge[0]
            if params.method == "sph":
                h = gas_scalar(sim, params.smooth_field, "kpc", positive=True)[keep]
                pairs = _sph_stencil(points, h, edges, measure, params.periodic)
            else:
                pairs = _stencil(points, edges, params.method, params.periodic)
        total, norm = _accumulate(values[keep], pairs, bins.nbins, None if weights is None else weights[keep])
        shape = (*measure.shape, *values.shape[1:])
        lengths = tuple(SimArray(e, "kpc") for e in edges)
        result: dict[str, Any] = {
            "axes": axes,
            "edges": lengths,
            "periodic": params.periodic,
            "method": params.method,
            "include_rightmost": tuple(a.include_rightmost for a in bins.axes),
            "cell_measure": SimArray(measure, units.kpc**bins.ndim),
        }
        for name, axis, edge in zip(SPATIAL[: bins.ndim], axes, lengths, strict=True):
            result[f"{name}_axis"] = axis
            result[f"{name}_edges"] = edge
        if weights is None:
            result["values"] = SimArray(total.reshape(shape), unit)
            result["density"] = SimArray(
                _scale(total, 1.0 / measure.ravel()).reshape(shape), unit / units.kpc**bins.ndim
            )
        else:
            result["weight"] = SimArray(norm.reshape(measure.shape), wunit)
            result["values"] = SimArray(_mean(total, norm).reshape(shape), unit)
        return result


def sample_grid(result: Mapping[str, Any], points: Any, field: str = "values", *, method: str = "cic") -> SimArray:
    """Sample a deposited field, projected map or stack of spectral channels.

    Points have shape (..., ndim) in bin order in kpc or convertible units.
    Trailing field dimensions survive sampling. Use method='ngp' for cell
    ownership or 'cic' for multilinear interpolation. Positions outside a
    nonperiodic grid and positive-weight contributions from missing cells
    return NaN. A grid's periodic flag wraps coordinates before sampling.
    """
    bounds = result.get("edges", tuple(result[k] for k in ("x_edges", "y_edges", "z_edges") if k in result))
    include = result.get("include_rightmost", (True,) * len(bounds))
    axes = result.get("axes", ())
    # Stored PPV data carry the channel axis alongside both spatial axes.
    if len(bounds) == 3 and len(axes) == 3 and axes[-1] == "velocity":
        bounds, include = bounds[:2], include[:2]
    edges = tuple(_lengths(x) for x in bounds)
    if not 1 <= len(edges) <= 3 or any(e.ndim != 1 or len(e) < 2 or np.any(np.diff(e) <= 0) for e in edges):
        raise ValueError("Supply one to three strictly increasing grid axes.")
    data = result[field]
    raw = np.asarray(data)
    dim = len(edges)
    if raw.shape[:dim] != tuple(len(e) - 1 for e in edges) or raw.dtype.kind not in "iuf":
        raise ValueError("Field shape must match the spatial grid.")
    if np.ma.isMaskedArray(data):
        raw = np.where(np.ma.getmaskarray(data), np.nan, raw)
    xyz = _points(points, dim)
    q = xyz.reshape(-1, dim).copy()
    periodic = result.get("periodic", False)
    inside = np.ones(len(q), dtype=bool)
    for coord, edge, right in zip(q.T, edges, include, strict=True):
        if periodic:
            coord[:] = (coord - edge[0]) % (edge[-1] - edge[0]) + edge[0]
        else:
            inside &= (coord >= edge[0]) & ((coord <= edge[-1]) if right else (coord < edge[-1]))
    tail = raw.shape[dim:]
    flat = raw.reshape(-1, *tail)
    out = np.zeros((len(q), *tail))
    out[~inside] = np.nan
    selected = np.flatnonzero(inside)
    for row, cell, fraction in _stencil(q[inside], edges, method, periodic):
        out[selected[row]] += _scale(flat[cell], fraction)
    return SimArray(out.reshape(xyz.shape[:-1] + tail), data.units if units.has_unit(data) else "1")


@PostprocessorBase.dataclass
class GridSample(PostprocessorBase[SimArray]):
    """Apply sample_grid to a live or stored upstream mapping."""

    signature_name = "pynbodyext.properties.GridSample"
    points: Any
    field: str = "values"
    method: str = "cic"

    def __post_init__(self) -> None:
        _freeze_points(self)

    def process(self, value: Mapping[str, Any]) -> SimArray:
        return sample_grid(value, self.points, self.field, method=self.method)


def _sample_sph(
    sim: SimSnap, points: np.ndarray, values: np.ndarray, smooth_field: str, box: float | None, normalize: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Accumulate all components with one spatial search and one coverage measure."""
    pos, scale = coordinates(sim, None)
    h = gas_scalar(sim, smooth_field, "kpc", positive=True)
    volume = gas_volume(sim) / units.kpc.in_units("cm") ** 3
    pairs = _kernel_pairs(pos * scale, h, points, box)
    total, norm = _accumulate(values, pairs, len(points), volume)
    return (_mean(total, norm) if normalize else total), norm


@PropertyBase.dataclass
class SPHSample(PropertyBase[dict[str, SimArray]]):
    """Interpolate gas fields at (...,3) physical points in the current frame.

    Each contributing particle has weight m/rho times the 3D cubic spline
    with support radius twice smooth. coverage gives the dimensionless sum
    of these weights. The normalized field is NaN without support. Choose
    normalize=False for the raw sum, e.g. sum(m W) for the density field.
    Bare positions default to kpc unless point_units is provided. The
    optional cubic box_size defaults to kpc. Periodic sampling
    uses only the nearest image of each particle.
    """

    signature_name = "pynbodyext.properties.SPHSample"
    points: Param[Any] = Param(target_units="kpc")
    field: str = "temp"
    point_units: str | None = Param.static(default=None, kw_only=True)
    field_units: str | None = Param.static(default=None, kw_only=True)
    smooth_field: str = Param.static(default="smooth", kw_only=True)
    normalize: bool = Param.static(default=True, kw_only=True)
    box_size: Param[Any] = Param(default=None, target_units="kpc", kw_only=True)

    def __post_init__(self) -> None:
        _freeze_points(self, preserve_units=True)
        if not isinstance(self.normalize, bool):
            raise ValueError("normalize must be a boolean.")

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, SimArray]:
        points = _points(params.points, 3)
        if params.point_units is not None:
            if units.has_unit(params.points):
                raise ValueError("Use point_units only for bare coordinates.")
            points = points * units.Unit(params.point_units).ratio("kpc", **sim.conversion_context())
        values, unit = _read(sim, params.field, params.field_units)
        box = None if params.box_size is None else _box_length(params.box_size)
        sampled, norm = _sample_sph(sim, points.reshape(-1, 3), values, params.smooth_field, box, params.normalize)
        return {
            "values": SimArray(sampled.reshape(points.shape[:-1] + values.shape[1:]), unit),
            "coverage": SimArray(norm.reshape(points.shape[:-1]), "1"),
        }
