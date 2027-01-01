"""Adapt measured Cartesian grids and spatial images to filament extraction."""

from collections.abc import Mapping
from typing import Any

import numpy as np
from pynbody import units

from pynbodyext.calculate.nodes.base import CalculatorBase  # noqa: F401 - inherited source annotation
from pynbodyext.calculate.nodes.postprocessors import PostprocessorBase
from pynbodyext.calculate.params.fields import Param, record_init_value  # noqa: F401 - inherited source annotation
from pynbodyext.extensions.postprocessors._filament_fields import (
    _cut_context,
    _field_context,
    _image_grid,
    _snapshot_cuts,
    _spatial,
)
from pynbodyext.imaging.image import ImageData
from pynbodyext.kernels._filament_detection import _extract
from pynbodyext.kernels.filaments import _length
from pynbodyext.kernels.surfaces import check_group_grid, clump_tree
from pynbodyext.kernels.values import _unit
from pynbodyext.util.arrays import array_unit_source, lengths_in_kpc, physical_unit, scalar_in_units, scaled_values

__all__ = ["FilamentSkeleton", "filament_skeleton"]


def _scales(scales: Any, method: str) -> tuple[float, ...]:
    if method not in ("geometric", "ridge", "persistence"):
        raise ValueError("Choose geometric, ridge or persistence.")
    if scales is None:
        if method == "ridge":
            raise ValueError("Supply at least one positive physical scale for ridge extraction.")
        return (0.0,)
    if isinstance(scales, str) or units.is_unit(scales) or np.ndim(scales) == 0:
        values = np.array([_length(scales, "scales", zero=True)])
    else:
        values = lengths_in_kpc(scales)
    if values.ndim != 1 or not len(values) or np.any(values < 0) or np.any(np.diff(values) <= 0):
        raise ValueError("scales must be an increasing sequence of nonnegative lengths.")
    if method == "ridge" and values[0] <= 0:
        raise ValueError("Ridge scales must be positive.")
    if method != "ridge" and len(values) != 1:
        raise ValueError("Only ridge detection selects among multiple scales.")
    return tuple(map(float, values))


def filament_skeleton(
    grid: Mapping[str, Any] | ImageData,
    threshold: Any,
    *,
    method: str = "geometric",
    field: str = "density",
    scales: Any = None,
    min_length: Any = 0,
    persistence: Any = 0,
    max_tangent_ratio: float | None = None,
    min_response: Any = 0,
    mask: Any = None,
    cut_context: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Extract a geometric, density-ridge or component-persistence graph from a spatial field.

    Parameters
    ----------
    grid : mapping or ImageData
        Scalar grid with two or three uniformly spaced spatial axes and
        optional periodic flag. Images require spatial length units.
    threshold : scalar
        Inclusive lower bound on the smoothed field in its physical units.
    method : {"geometric", "ridge", "persistence"}
        Thin a mask, localize transverse maxima or connect persistent peaks.
    field : str, default "density"
        Grid input key. Images supply their own scalar values.
    scales : length or sequence, optional
        Gaussian standard deviation in kpc, default zero. Ridge requires
        one or more increasing positive lengths.
    min_length : length, default 0
        Iteratively remove terminal branches shorter than this many kpc.
    persistence : scalar, default 0
        Minimum positive peak minus merge height, in field units, for persistence.
    max_tangent_ratio : float, optional
        For ridges, maximum absolute tangential curvature divided by
        the weakest normal curvature. Omit to leave the ratio unrestricted.
    min_response : scalar, default 0
        Minimum scale-normalized normal curvature in field units for ridge.
    cut_context : mapping, optional
        Conversion factors a and h for scalar cuts. Must agree with the measured field.
    mask : boolean array, optional
        True selects input cells in native order, including [y, x] for images.

    Returns
    -------
    dict
        A filament_graph in canonical spatial order, plus cell indices,
        heights, chosen scales, boundary flags and method metadata.
        Undersampled flags positive scales below the largest grid step.
        Thick flags vertices within a remaining complete 2-by-2 face.
        For ridges, refined indicates a converged local tensor fit.
        Persistence includes a separate pairs table. An empty graph has
        no branches. Isolated vertices can remain at zero minimum length.

    See Also
    --------
    FilamentSkeleton : Bind extraction to a calculator.
    filament_graph : Inspect branch incidence and winding.
    grid_clumps : Obtain masks for a finite volume.

    Notes
    -----
    Nonfinite cells never become vertices. Smooth by normalized convolution
    on valid support, reflecting at open boundaries. Thin with dual 8/4 or
    26/6 adjacency. For ridges, refine an initial Taylor step in the
    negative transverse eigenspace with the tensor-product quadratic
    on the same neighbourhood. Keep the Taylor estimate if this bounded
    local iteration cannot resolve a maximum. Check the sign across
    the leading truncation interval with twice the difference spacing.
    Missing outer support leaves the fine estimate with a boundary flag.
    Persistence descends the
    superlevel graph, joining components at saddles and retaining forest
    paths between surviving peaks. This measures zero-dimensional features.
    Different methods can yield different connectivity and critical labels.

    Examples
    --------
    >>> import numpy as np
    >>> from pynbodyext.properties import filament_skeleton
    >>> grid = {"axes": ("x", "y"), "edges": (np.arange(6),) * 2, "density": np.eye(5)}
    >>> g = filament_skeleton(grid, 0.5)
    >>> np.testing.assert_allclose(g["length"], [4 * np.sqrt(2)])
    """
    image = isinstance(grid, ImageData)
    src = _image_grid(grid, field) if isinstance(grid, ImageData) else grid
    axes, layout = _spatial(src, field)
    order = [layout.axes.index(a) for a in axes]
    step = layout.regular_steps()[order]
    origin = np.array([layout.edges[i][0] for i in order], dtype=float)
    periodic = src.get("periodic", False)
    if not isinstance(periodic, (bool, np.bool_)):
        raise ValueError("periodic must be boolean.")
    column = src[field]
    context = _field_context(grid, field)
    unit = _unit(array_unit_source(column))
    raw = np.asarray(column)
    if raw.shape != layout.shape or raw.dtype.kind not in "biuf":
        raise ValueError("Supply a real scalar field matching the spatial axes.")
    data = scaled_values(raw, unit.ratio(physical_unit(unit), **context)).astype(float, copy=False)
    unit = physical_unit(unit)
    if np.ma.isMaskedArray(column):
        data = np.where(np.ma.getmaskarray(column), np.nan, data)
    if mask is not None:
        include = np.asarray(mask)
        if image:
            include = include.T
        if np.ma.is_masked(mask) or include.dtype.kind != "b" or include.shape != data.shape:
            raise ValueError("mask must be a boolean selection matching the input field.")
        data = np.where(include, data, np.nan)
    context = _cut_context(context, cut_context)
    cut = scalar_in_units(threshold, unit, "threshold", **context)
    levels = _scales(scales, method)
    prom = scalar_in_units(persistence, unit, "persistence", **context)
    response = scalar_in_units(min_response, unit, "min_response", **context)
    if prom < 0 or (prom and method != "persistence"):
        raise ValueError("A positive persistence cut applies only to persistence.")
    if response < 0 or (response and method != "ridge"):
        raise ValueError("A positive min_response applies only to ridge.")
    if max_tangent_ratio is not None:
        max_tangent_ratio = scalar_in_units(max_tangent_ratio, "1", "max_tangent_ratio")
        if method != "ridge" or max_tangent_ratio < 0:
            raise ValueError("max_tangent_ratio must be nonnegative and applies only to ridge.")
    return _extract(
        np.ascontiguousarray(data.transpose(order)),
        axes,
        origin,
        step,
        unit,
        method=method,
        threshold=cut,
        scales=levels,
        min_length=_length(min_length, "min_length", zero=True),
        periodic=bool(periodic),
        persistence=prom,
        min_response=response,
        max_tangent_ratio=max_tangent_ratio,
    )


@PostprocessorBase.dataclass
class FilamentSkeleton(PostprocessorBase[dict[str, Any]]):
    """Extract a spatial filament graph from one upstream field or a selected clump.

    Parameters
    ----------
    threshold : scalar
        Inclusive smoothed field threshold. Bare numbers use field units.
    method : {"geometric", "ridge", "persistence"}
        Mask thinning, transverse density maxima or superlevel peak pairing.
    field : str, default "density"
        Grid key to read.
    scales : length or sequence, optional
        Gaussian sigma in kpc. Ridge requires positive scales.
    min_length : length, default 0
        Prune terminal paths shorter than this length in kpc.
    persistence : scalar, default 0
        Minimum peak prominence for persistence in field units.
    max_tangent_ratio : float, optional
        For ridges, maximum absolute tangential curvature divided by
        the weakest normal curvature. Omit to leave the ratio unrestricted.
    min_response : scalar, default 0
        Minimum transverse response for ridge in field units.
    group : int, optional
        Select one positive global group ID from a matching GridClumps result.
    cut_context : mapping, optional
        Conversion factors a and h for scalar cuts. Captured automatically
        from attached cuts and checked against the measured field at replay.
    source : calculator
        A grid, spatial image or, with group set, grid & groups
        or a Pipeline containing grid and groups.

    Returns
    -------
    dict
        Measured vertices, branch paths, physical lengths, critical labels,
        scale and quality flags. Empty inputs can have no paths.

    See Also
    --------
    filament_skeleton : Extract from a detached grid.
    FilamentProfile : Measure fields on a selected path.

    Notes
    -----
    The graph preserves its extraction method. Topological persistence
    measures component merging. A geometric junction has no implied
    density criticality. Supply only spatial axes and a consistent frame.

    Examples
    --------
    Use a snapshot with one positive mass at each centre along x and
    a single bin in y.

    >>> from pynbodyext.calculate import Bin1D
    >>> from pynbodyext.properties import FilamentSkeleton, ParticleDeposit
    >>> bins = Bin1D("x", edges=[0, 1, 2, 3]) @ Bin1D("y", edges=[0, 1])
    >>> plan = FilamentSkeleton(0.1, source=ParticleDeposit(bins))
    >>> assert plan(sim)["length"].size == 1
    """

    signature_name = "pynbodyext.properties.FilamentSkeleton"
    signature_version = 1
    threshold: Any
    method: str = "geometric"
    field: str = "density"
    scales: Any = None
    min_length: Any = 0
    persistence: Any = 0
    max_tangent_ratio: float | None = None
    min_response: Any = 0
    group: int | None = None
    cut_context: Mapping[str, float] | None = None

    def __post_init__(self) -> None:
        self.scales = _scales(self.scales, self.method)
        self.min_length = _length(self.min_length, "min_length", zero=True)
        for key in ("scales", "min_length"):
            record_init_value(self, key, getattr(self, key))
        _snapshot_cuts(self, "threshold", "persistence", "min_response")
        if self.max_tangent_ratio is not None:
            self.max_tangent_ratio = scalar_in_units(self.max_tangent_ratio, "1", "max_tangent_ratio")
            record_init_value(self, "max_tangent_ratio", self.max_tangent_ratio)

    def process(self, value: Any) -> dict[str, Any]:
        """Measure one graph, optionally restricted to an existing clump mask."""
        mask = None
        if self.group is not None:
            if isinstance(value, tuple) and len(value) == 2:
                value, groups = value
            elif isinstance(value, Mapping) and "groups" in value and "grid" in value:
                value, groups = value["grid"], value["groups"]
            else:
                raise ValueError("A group requires grid & groups or the corresponding named pipeline.")
            check_group_grid(groups, value)
            mask = clump_tree(groups).mask(self.group)
        return filament_skeleton(
            value,
            self.threshold,
            method=self.method,
            field=self.field,
            scales=self.scales,
            min_length=self.min_length,
            persistence=self.persistence,
            min_response=self.min_response,
            max_tangent_ratio=self.max_tangent_ratio,
            mask=mask,
            cut_context=self.cut_context,
        )
