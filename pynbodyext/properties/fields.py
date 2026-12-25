"""Conservative particle deposition and sampling on Cartesian grids and at arbitrary positions."""

from collections.abc import Mapping
from typing import Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap

from pynbodyext.calculate import BinNDResult, CalculatorBase, Param, PostprocessorBase, PropertyBase
from pynbodyext.calculate.bins._measurements._deposition import (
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
from pynbodyext.util._particle_fields import gas_scalar
from pynbodyext.util.arrays import lengths_in_kpc as _lengths

from ._gas import gas_volume
from ._neighbourhood import _box_length, coordinates

__all__ = ["ParticleDeposit", "sample_grid", "GridSample", "SPHSample"]


def _kernel_pairs(pos: np.ndarray, h: np.ndarray, targets: np.ndarray, box: Any) -> _Pairs:
    """Share one stream of neighbours across fields using this sampler's batch size."""
    return _sph_pairs(pos, h, targets, box, batch=_BATCH)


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

    Select particles and choose the deposition frame upstream. The example uses
    two unit solar masses.

    Parameters
    ----------
    bins : BinND
        One to three distinct Cartesian axes in the active particle frame.
    field : str, default "mass"
        Extensive quantity for sums or particle values for weighted means.
    method : {"ngp", "cic", "sph"}
        Use containing cells, cloud-in-cell (default) or normalized spline
        weights.
    weight_field : str, optional
        Choose weighted means by supplying a particle weight.
    field_units : str, optional
        Convert the deposited values before accumulation.
    smooth_field : str, default "smooth"
        SPH smoothing length h in position-compatible units.
    periodic : bool, default False
        Repeat the grid using its edge spans as box lengths.

    Returns
    -------
    dict
        .run(sim).value contains axes, physical edges in kpc, values, and either
        density or weight. The leading array axes follow the bin plan.

    See Also
    --------
    sample_grid : Interpolate measured fields at specified points.

    Notes
    -----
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

    Examples
    --------
    Use gas at x = 0.5 and 1.5 kpc, y = 0.5 kpc, with opposite z velocities of -10
    and 10 km/s. The xy bin plan sky has edges [0, 1, 2] and [0, 1] kpc.

    >>> import numpy as np
    >>> from pynbodyext.properties import ParticleDeposit
    >>> data = ParticleDeposit(sky)(gas)
    >>> np.testing.assert_allclose(data["values"].sum().in_units("Msol"), 2)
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
        """Deposit particle fields on a Cartesian grid sharing the same particle view, with optional weights."""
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

    Parameters
    ----------
    result : mapping
        Deposited values and bin edges, with optional periodicity.
    points : array-like
        Sample coordinates in kpc with spatial dimensions last, in bin order.
    field : str, default "values"
        Name of a measured array on the input grid.
    method : {"cic", "ngp"}
        Interpolate linearly (default) or take the containing cell.

    Returns
    -------
    SimArray
        Field samples in original units, preserving vector or channel dimensions.

    See Also
    --------
    GridSample : Attach interpolation to a measurement graph.

    Notes
    -----
    Points have shape (..., ndim) in bin order in kpc or convertible units.
    Trailing field dimensions survive sampling. Use method='ngp' for cell
    ownership or 'cic' for multilinear interpolation. Positions outside a
    nonperiodic grid and positive-weight contributions from missing cells
    return NaN. A grid's periodic flag wraps coordinates before sampling.

    Examples
    --------
    Use a uniform 2 x 2 x 2 xyz grid with unit-kpc cells spanning [0, 2] per axis.
    The values field is 1 K everywhere.

    >>> import numpy as np
    >>> from pynbodyext.properties import sample_grid
    >>> out = sample_grid(grid, [[1, 1, 1]])
    >>> np.testing.assert_allclose(out.in_units("K"), [1])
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
    """Interpolate a live or stored grid at physical sample coordinates.

    Parameters
    ----------
    points : array-like
        Sample coordinates in kpc with spatial dimensions last, in bin order.
    field : str, default "values"
        Name of a measured array on the input grid.
    method : {"cic", "ngp"}
        Interpolate linearly (default) or take the containing cell.
    source : calculator
        Upstream grid, map or spectral cube.

    Returns
    -------
    SimArray
        .run(sim).value has the point shape without the last coordinate axis,
        followed by any field components, in the input field units.

    See Also
    --------
    sample_grid : Interpolate an existing mapping.

    Notes
    -----
    The example deposits unit solar masses. Multilinear interpolation combines
    cell-centred values. Out-of-domain positions on a nonperiodic grid return NaN.

    Examples
    --------
    Use gas at x = 0.5 and 1.5 kpc, y = 0.5 kpc, with opposite z velocities of -10
    and 10 km/s. The xy bin plan sky has edges [0, 1, 2] and [0, 1] kpc.

    >>> import numpy as np
    >>> from pynbodyext.properties import GridSample, ParticleDeposit
    >>> plan = GridSample([[0.5, 0.5]], source=ParticleDeposit(sky))
    >>> np.testing.assert_allclose(plan(gas).in_units("Msol"), [1])
    """

    signature_name = "pynbodyext.properties.GridSample"
    points: Any
    field: str = "values"
    method: str = "cic"

    def __post_init__(self) -> None:
        _freeze_points(self)

    def process(self, value: Mapping[str, Any]) -> SimArray:
        """Interpolate the chosen grid field at the configured physical points in grid axis order."""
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

    Parameters
    ----------
    points : array-like
        Physical xyz positions with shape (..., 3).
    field : str, default "temp"
        Gas quantity to interpolate.
    point_units : str, optional
        Units for bare coordinates, default kpc.
    field_units : str, optional
        Requested output units for the field.
    smooth_field : str, default "smooth"
        SPH smoothing length h in position-compatible units.
    normalize : bool, default True
        Divide by the local sum of kernel weights.
    box_size : length, optional
        Cubic period, bare in kpc.

    Returns
    -------
    dict
        .run(sim).value contains interpolated values and dimensionless coverage at
        each point.

    See Also
    --------
    ParticleDeposit : Spread particle weights over spatial bins.

    Notes
    -----
    Each contributing particle has weight m/rho times the 3D cubic spline
    with support radius twice smooth. coverage gives the dimensionless sum
    of these weights. The normalized field is NaN without support. Choose
    normalize=False for the raw sum, e.g. sum(m W) for the density field.
    Bare positions default to kpc unless point_units is provided. The
    optional cubic box_size defaults to kpc. Periodic sampling
    uses only the nearest image of each particle.

    Examples
    --------
    Use two 1 Msol gas particles at (0.5, 0.5, 0.5) and (1.5, 0.5, 0.5) kpc. Both
    have temperature 10^7 K, density 1 Msol/kpc³ and smoothing length 0.4 kpc.

    >>> import numpy as np
    >>> from pynbodyext.properties import SPHSample
    >>> out = SPHSample([[0.5, 0.5, 0.5]])(gas)
    >>> np.testing.assert_allclose(out["values"].in_units("K"), [1e7])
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
        """Sample a gas field at physical coordinates using the configured SPH smoothing lengths."""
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
