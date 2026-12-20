"""Conservative particle deposition and sampling on Cartesian grids and at arbitrary positions."""

from collections.abc import Mapping
from typing import Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap

from pynbodyext.calculate import BinNDResult, CalculatorBase, Param, PostprocessorBase, PropertyBase
from pynbodyext.calculate.bins._deposition import (
    _BATCH,
    _accumulate as _accumulate,
    _kernel_pairs as _sph_pairs,
    _mean as _mean,
    _Pairs,
    _physical_unit as _physical_unit,
    _read as _read,
    _scale as _scale,
    _stencil as _stencil,
    deposit_fields,
    validate_options,
)
from pynbodyext.calculate.bins._values import _unit_text
from pynbodyext.calculate.params.fields import record_init_value

from ._gas import gas_scalar, gas_volume
from ._neighbourhood import _box_length, coordinates

__all__ = ["ParticleDeposit", "sample_grid", "GridSample", "SPHSample"]


def _kernel_pairs(pos: np.ndarray, h: np.ndarray, targets: np.ndarray, box: Any) -> _Pairs:
    """Share one stream of neighbours across fields using this sampler's batch size."""
    return _sph_pairs(pos, h, targets, box, batch=_BATCH)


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


@PropertyBase.dataclass
class ParticleDeposit(PropertyBase[dict[str, Any]]):
    """Distribute particle quantities on one to three distinct Cartesian bin axes.

    Use method='ngp' to fill the containing bin or 'cic' to distribute
    linearly between cell centres, clamping at the outer centres. 'sph'
    uses a cubic spline of support 2h (projected on two axes), normalized
    per particle over the cells reached. Unresolved kernels fall back to
    CIC. By default only centres selected by bins contribute.
    With periodic=True all centres wrap into the grid itself as the
    periodic box, using minimum image distances. For a physical SPH render
    with external contributions and no discrete renormalization use the
    existing bins.sph_render.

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
        validate_options(self.method, self.periodic)
        if isinstance(self.bins, CalculatorBase) and self.bins.scope.transforms:
            raise ValueError("Apply transforms to ParticleDeposit or its Pipeline instead of bins.")

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, Any]:
        bins = params.bins
        if not isinstance(bins, BinNDResult) or bins.sim is not sim or bins.model.particle_bin is None:
            raise ValueError("bins must share the same particle view.")
        return deposit_fields(
            bins,
            field=params.field,
            method=params.method,
            weight_field=params.weight_field,
            field_units=params.field_units,
            smooth_field=params.smooth_field,
            periodic=params.periodic,
            scalar_only=False,
            batch=_BATCH,
        )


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
    for row, cell, fraction in _stencil(q[inside], edges, method, periodic, batch=_BATCH):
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
