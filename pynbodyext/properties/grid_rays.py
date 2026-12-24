"""Ordered chords and finite-depth projections of piecewise constant Cartesian cells."""

from collections.abc import Mapping
from typing import Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.calculate import PostprocessorBase
from pynbodyext.calculate.bins.images import ImagePlan, ProjectionImage
from pynbodyext.calculate.params.fields import record_init_value
from pynbodyext.util.arrays import scalar_in_units as _scalar
from pynbodyext.util.camera import Camera as Camera, _check_mask, _coordinates
from pynbodyext.util.rays import (
    _RAY_BATCH_SIZE,
    _Chords as _Chords,
    _chords,
    _native_projection,
    _point,
    _prepare,
    _project_grid,
    _project_rays as _reduce_rays,
    _sources,
    _stats,
    _units,
    project_grid as project_grid,
)

__all__ = ["Camera", "GridRay", "OffAxisProjection", "grid_ray", "off_axis_projection", "project_grid", "ray_transfer"]

_Grid = Mapping[str, Any]


def _freeze(node: Any, **params: Any) -> None:
    for key, raw in params.items():
        value = raw
        if isinstance(value, (np.ndarray, list)):
            value = np.asarray(value).tolist()
            if isinstance(value, list):
                value = tuple(value)
        setattr(node, key, value)
        record_init_value(node, key, value)


def grid_ray(
    grid: _Grid, start: Any, end: Any, *, field: str = "values", weight_field: str | None = None
) -> dict[str, Any]:
    """Trace a finite segment with ordered, positive cell chords.

    Parameters
    ----------
    grid : mapping
        Cartesian 3D grid or aligned deposited fields with ordered edges.
    start, end : array-like
        Distinct xyz endpoints in physical kpc.
    field : str, default "values"
        Scalar cell field to integrate.
    weight_field : str, optional
        Field weighting the mean and variance along the path.

    Returns
    -------
    dict
        Ordered indices, entry and exit coordinates and chord lengths in kpc,
        field integral, coverage, moments and peak location.

    See Also
    --------
    ray_transfer : Propagate emission through absorbing cells.

    Notes
    -----
    Use a single grid or a mapping of aligned grid products. Each named
    product supplies its same-named column if present, otherwise values.
    Use physical xyz endpoints (bare kpc). Positions are unwrapped, indices
    follow grid axis order. Periodic rays follow the specified displacement,
    including multiple crossings. Each cell contributes its value times
    traversed length to integral. Coverage divides finite field length by
    the requested length. The first maximum wins ties and peak_depth is its
    chord midpoint from start. No data gives NaN statistics. Optional positive
    finite weights affect only the mean, central variance and weight_integral.

    Examples
    --------
    Use a uniform 2 x 2 x 2 xyz grid with unit-kpc cells spanning [0, 2] per axis.
    The values field is constant at 1 K.

    >>> import numpy as np
    >>> from pynbodyext.properties import grid_ray
    >>> ray = grid_ray(grid, [0, 0.5, 0.5], [2, 0.5, 0.5])
    >>> np.testing.assert_allclose(ray["integral"].in_units("K kpc"), 2)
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

    Parameters
    ----------
    grid : mapping
        Physical 3D grid containing aligned emission and absorption fields.
    start, end : array-like
        Distinct xyz endpoints in physical kpc.
    emissivity_field : str, default "emissivity"
        Volume source j in intensity per length.
    opacity_field : str, default "opacity"
        Nonnegative absorption coefficient alpha in inverse length.
    incident : scalar, optional
        Intensity incident at the start, default zero.

    Returns
    -------
    dict
        Emergent intensity, dimensionless optical_depth and fractional coverage.

    See Also
    --------
    grid_ray : Integrate an optically thin field along the same ray.

    Notes
    -----
    Supply j in intensity per length and nonnegative alpha in inverse
    length. Incident intensity defaults to zero. Outside the grid is vacuum.
    A missing in-grid layer invalidates the result. No cosmological factors
    or angular normalization are applied.

    For a homogeneous segment of length l and transmission T = exp(-alpha l),
    propagate I_out = T I_in + (1 - T) j/alpha. At zero opacity add j l.

    Examples
    --------
    Use a uniform 2 x 2 x 2 xyz grid with unit-kpc cells spanning [0, 2] per axis.
    With j = 1 K/kpc and alpha = 1/kpc, the source function is 1 K.

    >>> import numpy as np
    >>> from pynbodyext.properties import ray_transfer
    >>> from pynbody.array import SimArray
    >>> j = SimArray(np.ones((2, 2, 2)), "K kpc^-1")
    >>> a = SimArray(np.ones((2, 2, 2)), "kpc^-1")
    >>> cells = dict(grid, emissivity=j, opacity=a)
    >>> out = ray_transfer(cells, [0, 0.5, 0.5], [2, 0.5, 0.5])
    >>> np.testing.assert_allclose(out["intensity"].in_units("K"), 1 - np.exp(-2))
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


def _project_rays(
    source: _Grid,
    data: np.ndarray,
    weight: np.ndarray | None,
    start: np.ndarray,
    end: np.ndarray,
    length_scale: float = 1.0,
    output: dict[str, np.ndarray] | None = None,
) -> dict[str, np.ndarray] | None:
    """Use the same native binding for grid and light-cone projections."""
    return _reduce_rays(
        source, data, weight, start, end, length_scale, output, kernel=_native_projection(), trace=_chords
    )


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

    Parameters
    ----------
    grid : mapping
        Three-dimensional cell fields and Cartesian edges.
    center : array-like
        Physical xyz centre in kpc.
    normal : array-like
        Nonzero direction of parallel rays.
    width : length or pair
        Physical horizontal and vertical spans in kpc.
    depth : length
        Positive path length along the normal in kpc.
    resolution : int or pair
        Horizontal and vertical pixel counts.
    north : array-like, optional
        Reference vector setting the projected vertical axis.
    field : str, default "values"
        Scalar cell field to integrate.
    weight_field : str, optional
        Field weighting the mean and variance along the path.

    Returns
    -------
    dict
        Maps of line integrals, means and coverage in horizontal, vertical order.

    See Also
    --------
    grid_ray : Inspect cell intersections along one line.

    Notes
    -----
    Supply xyz center, width (scalar or pair), positive depth and resolution
    (scalar or pair). Bare lengths are in kpc. North projects onto the
    vertical axis. Maps use horizontal, vertical bin order. For a finite
    thickness slice use mean. See grid_ray for statistic definitions.

    Examples
    --------
    Use a uniform 2 x 2 x 2 xyz grid with unit-kpc cells spanning [0, 2] per axis.
    The values field is 1 K throughout a depth of 2 kpc.

    >>> import numpy as np
    >>> from pynbodyext.properties import off_axis_projection
    >>> out = off_axis_projection(grid, [1, 1, 1], [0, 0, 1], 2, 2, 2)
    >>> np.testing.assert_allclose(out["integral"].in_units("K kpc"), 2)
    """
    camera = Camera(center, normal, width, depth, resolution, north=north)
    result = _project_grid(grid, camera, field, weight_field, _RAY_BATCH_SIZE, _native_projection(), trace=_chords)
    # Keep the original off-axis mapping unchanged for existing recipes.
    result.pop("projection", None)
    return result


@PostprocessorBase.dataclass
class GridRay(PostprocessorBase[dict[str, Any]]):
    """Trace a grid_ray through a deposited field or a Pipeline of aligned grids.

    Parameters
    ----------
    start, end : array-like
        Distinct xyz endpoints in physical kpc.
    field : str, default "values"
        Scalar cell field to integrate.
    weight_field : str, optional
        Field weighting the mean and variance along the path.
    source : calculator
        Upstream spatial grid or pipeline of aligned fields.

    Returns
    -------
    dict
        .run(sim).value contains cell indices, chord lengths in kpc, line
        integral, moments and coverage.

    See Also
    --------
    grid_ray : Trace a ray through a detached mapping.

    Notes
    -----
    Sum field values times traversed lengths. A mass density yields a column mass
    per area. Cell values are piecewise constant.

    Examples
    --------
    Use two 1 Msol gas particles at (0.5, 0.5, 0.5) and (1.5, 0.5, 0.5) kpc.

    >>> import numpy as np
    >>> from pynbodyext.properties import GridRay, ParticleDeposit
    >>> from pynbodyext.calculate import Bin1D
    >>> bins = Bin1D("x", edges=[0, 1, 2]) @ Bin1D("y", edges=[0, 1]) @ Bin1D("z", edges=[0, 1])
    >>> src = ParticleDeposit(bins, method="ngp")
    >>> ray = GridRay([0, 0.5, 0.5], [2, 0.5, 0.5], field="density", source=src)
    >>> np.testing.assert_allclose(ray(gas)["integral"].in_units("Msol kpc^-2"), 2)
    """

    signature_name = "pynbodyext.properties.GridRay"
    start: Any
    end: Any
    field: str = "values"
    weight_field: str | None = None

    def __post_init__(self) -> None:
        _freeze(self, start=_point(self.start), end=_point(self.end))

    def process(self, value: _Grid) -> dict[str, Any]:
        """Integrate a grid field along the specified segment with an optional weighting field."""
        return grid_ray(value, self.start, self.end, field=self.field, weight_field=self.weight_field)


@PostprocessorBase.dataclass
class OffAxisProjection(PostprocessorBase[dict[str, Any]]):
    """Reduce finite rays from a deposited field or a Pipeline of aligned grids.

    Parameters
    ----------
    center : array-like
        Physical xyz centre in kpc.
    normal : array-like
        Nonzero direction of parallel rays.
    width : length or pair
        Physical horizontal and vertical spans in kpc.
    depth : length
        Positive path length along the normal in kpc.
    resolution : int or pair
        Horizontal and vertical pixel counts.
    north : array-like, optional
        Reference vector setting the projected vertical axis.
    field : str, default "values"
        Scalar cell field to integrate.
    weight_field : str, optional
        Field weighting the mean and variance along the path.
    source : calculator
        Upstream Cartesian grid or pipeline of aligned fields.

    Returns
    -------
    dict
        .run(sim).value contains integral, mean and coverage maps in horizontal,
        vertical bin order.

    See Also
    --------
    off_axis_projection : Project an existing grid.

    Notes
    -----
    Cast one finite parallel ray through each pixel centre. Integrating the
    piecewise constant density along each chord gives column mass per unit area.
    This is a sample at the pixel centre, without averaging over its footprint.

    Examples
    --------
    Use two 1 Msol gas particles at (0.5, 0.5, 0.5) and (1.5, 0.5, 0.5) kpc.

    >>> import numpy as np
    >>> from pynbodyext.properties import OffAxisProjection, ParticleDeposit
    >>> from pynbodyext.calculate import Bin1D
    >>> bins = Bin1D("x", edges=[0, 1, 2]) @ Bin1D("y", edges=[0, 1]) @ Bin1D("z", edges=[0, 1])
    >>> src = ParticleDeposit(bins, method="ngp")
    >>> plan = OffAxisProjection([1, 0.5, 0.5], [1, 0, 0], 1, 2, 1, field="density", source=src)
    >>> np.testing.assert_allclose(plan(gas)["integral"].in_units("Msol kpc^-2"), [[2]])
    """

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
        for value in (self.center, self.normal, self.depth, self.resolution, self.north):
            _check_mask(value)
        width = self.width if isinstance(self.width, str) else _coordinates(self.width, "kpc")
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
        """Project a grid field along finite rays through an oriented detector with optional weighting."""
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

    def image(self, field: str = "integral") -> ImagePlan:
        """Select an oriented statistic for subsequent image operations."""
        return ProjectionImage(field)(self)
