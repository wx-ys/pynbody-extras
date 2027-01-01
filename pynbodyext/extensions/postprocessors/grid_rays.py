"""Ordered chords and finite-depth projections of piecewise constant Cartesian cells."""

from typing import Any

from pynbodyext.calculate.bins.images import ImagePlan, ProjectionImage
from pynbodyext.calculate.nodes.base import CalculatorBase  # noqa: F401 - inherited source annotation
from pynbodyext.calculate.nodes.postprocessors import PostprocessorBase
from pynbodyext.calculate.params.fields import Param  # noqa: F401 - inherited source annotation
from pynbodyext.extensions._shared.parameters import _freeze
from pynbodyext.kernels.grid_rays import _Grid, grid_ray, off_axis_projection
from pynbodyext.util.arrays import scalar_in_units as _scalar
from pynbodyext.util.camera import _check_mask, _coordinates
from pynbodyext.util.rays import _point

__all__ = ["GridRay", "OffAxisProjection"]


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
    signature_version = 1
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
    signature_version = 1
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
