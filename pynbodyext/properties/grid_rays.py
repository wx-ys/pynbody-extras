"""Ordered chords and finite-depth projections of piecewise constant Cartesian cells."""

from collections.abc import Mapping
from typing import Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.calculate import PostprocessorBase
from pynbodyext.calculate.bins.images import ImagePlan, ProjectionImage
from pynbodyext.calculate.params.fields import record_init_value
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

from .columns import _scalar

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

    Supply xyz center, width (scalar or pair), positive depth and resolution
    (scalar or pair). Bare lengths are in kpc. North projects onto the
    vertical axis. Maps use horizontal, vertical bin order. For a finite
    thickness slice use mean. See grid_ray for statistic definitions.
    """
    camera = Camera(center, normal, width, depth, resolution, north=north)
    result = _project_grid(grid, camera, field, weight_field, _RAY_BATCH_SIZE, _native_projection(), trace=_chords)
    # Keep the original off-axis mapping unchanged for existing recipes.
    result.pop("projection", None)
    return result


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
