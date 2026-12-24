"""Detached Cartesian scalar fields for scientific projections and ordered rendering."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Generic, Protocol, TypeVar, cast

import numpy as np
from pynbody.array import SimArray

from pynbodyext.calculate.interfaces import register_node_factory
from pynbodyext.calculate.nodes.base import CalculatorBase  # noqa: TC001 - public annotations
from pynbodyext.calculate.nodes.post import BoundPost, Post, PostNamespace
from pynbodyext.calculate.store.measurements import Measurement
from pynbodyext.util._type import UnitLike  # noqa: TC001 - public annotations
from pynbodyext.util.arrays import grid_context, increasing_edges, lengths_in_kpc, physical_unit
from pynbodyext.util.camera import Camera  # noqa: TC001 - public annotations

from ._projection import _edges_kpc
from ._values import _array, _unit
from .arrays import Field3D
from .images import ImagePlan, ProjectionImage, image_type  # noqa: F401 - resolve deferred image annotations
from .voronoi import VoronoiData, _volume_backend  # noqa: TC001 - public annotations

if TYPE_CHECKING:
    from pynbodyext.imaging.image import ImageData
    from pynbodyext.imaging.volume import RenderResult, StellarLayer, TransferFunction
else:
    from typing import ForwardRef

    ImageData = ForwardRef("image_type()")
    RenderResult = ForwardRef("_volume_backend().RenderResult")
    StellarLayer = ForwardRef("_volume_backend().StellarLayer")
    TransferFunction = ForwardRef("_volume_backend().TransferFunction")


T_co = TypeVar("T_co", covariant=True)


class _ObservationRequest(Protocol[T_co]):
    def apply(self, value: VolumeData, /) -> T_co: ...


class VolumeData(Measurement):
    """A particle-free grid in bin order with kpc edges and physical scalar fields.

    The selected field is stored under the key "values". Use from_fields
    to choose all column names. A mass sum remains a mass sum. For a
    column density, project a density field instead.

    Attributes
    ----------
    axes : tuple of str
        Three Cartesian axis names in array dimension order.
    edges : tuple of SimArray
        Physical boundaries in kpc, one more than the cell count on each axis.
    include_rightmost : tuple of bool
        Whether the final right boundary belongs to each bin axis.
    periodic : bool
        Whether rays repeat the box beyond the supplied boundaries.

    See Also
    --------
    VolumeData.from_arrays : Copy numeric columns with declared units and masks.
    VolumeData.from_fields : Combine three-dimensional bin fields on one grid.
    View : Apply multiple line-of-sight measurements to the same volume.

    Notes
    -----
    Read a scalar column by name. Its dimensions follow axes even when the
    order differs from xyz. A mask in from_arrays turns the selected entries
    into NaN. For a cell with mass M and physical widths Δx, Δy and Δz, the
    uniform density is M / (Δx Δy Δz). A ray integral multiplies this density
    by each traversed length, so variable cell widths affect the column.

    Examples
    --------
    >>> import numpy as np
    >>> from pynbodyext.calculate import VolumeData, view
    >>> from pynbodyext.util.camera import Camera
    >>> rho = np.array([[[2., 5.]]])
    >>> volume = VolumeData.from_arrays(rho, edges=([0, 1], [0, 1], [0, 1, 3]),
    ...                                 units="Msol kpc^-3")
    >>> camera = Camera([0.5, 0.5, 1.5], [0, 0, 1], 1, 3, 1)
    >>> result = volume.observe(view(camera).integral(name="surface"))
    >>> assert np.isclose(result.image("surface").data[0, 0], 2 * 1 + 5 * 2)
    """

    axes: tuple[str, ...]
    edges: tuple[SimArray, ...]
    include_rightmost: tuple[bool, ...]
    periodic: bool

    @classmethod
    def from_arrays(
        cls,
        values: Any,
        *,
        edges: Any,
        axes: tuple[str, ...] = ("x", "y", "z"),
        units: Any = None,
        mask: Any = None,
        include_rightmost: tuple[bool, ...] = (True, True, True),
        periodic: bool = False,
    ) -> VolumeData:
        """Copy scalar arrays in declared dimension order with one physical edge vector per axis.

        Pass one array or a mapping of names to arrays. Bare edges are in kpc.
        Units and Boolean masks may be shared or supplied by field name.
        A unit labels bare samples and converts an already unit-bearing array.
        True mask entries become NaN. Axis order and boundary flags are preserved.
        """
        from ._viz_arrays import cartesian_arrays

        return cls(cartesian_arrays(values, axes, edges, include_rightmost, periodic, units, mask))

    def observe(self, request: _ObservationRequest[T]) -> T:
        """Apply a fixed observation request to a detached grid."""
        return request.apply(self)

    @classmethod
    def from_fields(cls, *, periodic: bool = False, **fields: Field3D) -> VolumeData:
        """Copy named fields on a common grid.

        Set periodic to repeat this box when tracing.
        """
        if not isinstance(periodic, bool):
            raise TypeError("periodic must be a Boolean.")
        if not fields:
            raise ValueError("Supply at least one named field.")
        volume = cls(periodic=periodic)
        for name, field in fields.items():
            volume._add(name, field)
        return volume

    def _add(self, name: str, field: Field3D) -> None:
        if (
            not isinstance(name, str)
            or not name.isidentifier()
            or name in self
            or name in ("axes", "edges", "include_rightmost", "periodic")
        ):
            raise ValueError("Use a distinct field identifier that does not replace grid geometry.")
        if not isinstance(field, Field3D):
            raise TypeError("A volume requires a Field3D for each scalar column.")
        grid = field._require_grid("volume")
        axes = tuple(axis.prop for axis in grid.axes)
        if len(axes) != 3 or not all(isinstance(a, str) for a in axes) or set(axes) != set("xyz"):
            raise ValueError("A volume requires three distinct Cartesian axes x, y and z.")
        edges = tuple(SimArray(increasing_edges(_edges_kpc(None, grid, i), "edges"), "kpc") for i in range(3))
        flags = tuple(axis.include_rightmost for axis in grid.axes)
        if "axes" not in self:
            self.update(axes=axes, edges=edges, include_rightmost=flags)
        elif (
            axes != self.axes
            or flags != self.include_rightmost
            or any(not np.array_equal(a, b) for a, b in zip(edges, self.edges, strict=True))
        ):
            raise ValueError("Volume fields must align in axis order, physical edges and boundary flags.")
        source = _unit(field)
        target = physical_unit(source)
        scale = source.ratio(target, **grid_context(grid))
        raw = _array(field)
        data = raw.copy() if scale == 1 else np.multiply(raw, scale, dtype=float)
        self[name] = SimArray(data, target, copy=False)

    def with_field(self, name: str, field: Field3D) -> VolumeData:
        """Return a new mapping sharing existing columns, with a detached copy of field."""
        result = VolumeData(self)
        result._add(name, field)
        return result

    @property
    def post(self) -> PostNamespace:
        """Apply a registered VolumePost to this grid."""
        return PostNamespace(VolumePost.available, self)

    def smooth(self, sigma: float | UnitLike | SimArray, *, field: str = "values") -> VolumeData:
        """Smooth one field with a physical Gaussian width in kpc."""
        return VolumeSmooth(sigma, field).apply(self)

    def gradient(self, axis: str, *, field: str = "values") -> VolumeData:
        """Differentiate a field along one named Cartesian direction.

        Notes
        -----
        Differentiate cell samples with respect to physical centre positions. Interior
        differences account for unequal spacings. Nonperiodic endpoints use one-sided slopes.
        The derivative has field units per length.

        Examples
        --------
        Use a 1 by 1 by 2 VolumeData ``grid`` with two 1 kpc cells along z and temp = [10, 30]
        K.

        >>> import numpy as np
        >>> slope = grid.gradient("z", field="temp")
        >>> np.testing.assert_allclose(slope["temp"].in_units("K kpc^-1"), 20)
        """
        return VolumeGradient(axis, field).apply(self)

    def slice(self, axis: str, index: int, *, field: str = "values") -> ImageData:
        """Extract an oriented plane at one cell index.

        Notes
        -----
        Fix one Cartesian index and retain the field values in their original units. The
        remaining axes give the horizontal and vertical coordinates. A negative index counts
        from the last cell.

        Examples
        --------
        Use a 1 by 1 by 2 VolumeData ``grid`` with two 1 kpc cells along z and temp = [10, 30]
        K.

        >>> import numpy as np
        >>> plane = grid.slice("z", -1, field="temp")
        >>> np.testing.assert_allclose(plane.data, [[30]])
        """
        return VolumeSlice(axis, index, field).apply(self)

    def project(
        self, camera: Camera, *, field: str = "values", weight_field: str | None = None, statistic: str = "integral"
    ) -> ImageData:
        """Project one scalar using the same validation and reduction as a View.

        Notes
        -----
        For path segments of length dl the default integral is sum(f dl). A weighted mean
        gives sum(f w dl) / sum(w dl) in field units over finite samples with positive weight
        w. Each ray supplies one image pixel.

        Examples
        --------
        Use a one-pixel ``camera`` pointing along +z through two successive 1 kpc cells of a
        VolumeData ``grid`` with temp = [10, 30] K and rho = [1, 3] Msol kpc^-3.

        >>> import numpy as np
        >>> image = grid.project(camera, field="temp", statistic="mean", weight_field="rho")
        >>> np.testing.assert_allclose(image.data, [[25]])
        """
        from pynbodyext.imaging.volume._observation import observe
        from pynbodyext.util.rays import projection_statistic

        mode = projection_statistic(statistic, weight_field)
        images, _ = observe(self, camera, ((statistic, mode, field, weight_field),), None, None, 4096)
        return images[statistic]

    def render(
        self, camera: Camera, transfer: TransferFunction, *, batch_size: int = 4096, stars: StellarLayer | None = None
    ) -> RenderResult:
        """Render gas and optional stellar point sources with the shared scientific camera."""
        return _volume_backend().render(self, camera, transfer, batch_size=batch_size, stars=stars)


def _restore_multiband(pairs: tuple[tuple[str, ImageData], ...]) -> Any:
    # Store ordered pairs because the portable dict codec sorts keys.
    bands = dict(pairs)
    if len(bands) != len(pairs):
        raise ValueError("Cannot restore duplicate band names.")
    return _volume_backend().MultibandImage(bands)


register_node_factory("multiband_v1", _restore_multiband)
register_node_factory("volume_type", lambda: VolumeData)


@dataclass(frozen=True)
class AsVolume(Post[Field3D, VolumeData], name="as_volume"):
    """Replay the original generic BoundPost exported before VolumePlan."""

    def process(self, value: Field3D) -> VolumeData:
        """Read the Cartesian volume representation of a measured three-dimensional field."""
        return value.volume


T = TypeVar("T")


class VolumePost(Post[VolumeData, T], Generic[T]):
    """Define a reusable operation on a measured Cartesian volume.

    Returns
    -------
    object
        The concrete process method determines the return type. Calling apply
        evaluates the operation on a VolumeData value.

    See Also
    --------
    VolumeSlice : Extract a physical plane as an image.

    Notes
    -----
    The operation receives a volume with read-only array views, including the
    physical bin edges. Implement process on a named subclass. Declare a
    VolumeTransform when later grid operations should remain available on the
    bound result.

    Examples
    --------
    Use a stellar snapshot sim at x = [0.25, 0.75, 1.5] kpc with y = z = 0.5 kpc
    and masses [1, 3, 5] Msol.

    >>> import numpy as np
    >>> from pynbodyext.calculate.bins.volumes import VolumePost, VolumeSlice
    >>> from pynbodyext.calculate import Bin1D
    >>> x = Bin1D("x", edges=[0, 1, 2])
    >>> y = Bin1D("y", edges=[0, 1])
    >>> z = Bin1D("z", edges=[0, 1])
    >>> volume = (x @ y @ z)["mass.sum.density"].volume
    >>> data = volume(sim)
    >>> op = VolumeSlice("z", 0)
    >>> assert isinstance(op, VolumePost)
    >>> np.testing.assert_allclose(op.apply(data).data, [[4, 5]])
    """

    family = "volume"

    def apply(self, value: VolumeData) -> T:
        """Validate the measured volume and pass read-only views of its arrays and edges to the operation."""
        if not isinstance(value, VolumeData):
            raise TypeError("VolumePost requires VolumeData. Select a Cartesian field and use .volume.")

        def readonly(array: Any) -> Any:
            view = array.view()
            view.flags.writeable = False
            return view

        snapshot = VolumeData({k: readonly(v) if isinstance(v, np.ndarray) else v for k, v in value.items()})
        snapshot["edges"] = tuple(readonly(edge) for edge in value.edges)
        return super().apply(snapshot)


class VolumePlan(BoundPost[VolumeData]):
    """Keep a three-dimensional field as a replayable volume for transformations and projection.

    Parameters
    ----------
    operation : str
        Registered operation identifier, supplied by the binding operation.
    version : int
        Operation revision required when reconstructing the recipe.
    _config : dict
        Serialized operation settings. Use the public binding syntax below.
    source : calculator
        Cartesian field plan or another volume-producing operation.

    Returns
    -------
    VolumeData
        .run(sim).value contains detached scalar fields and physical axis edges in
        bin order.

    See Also
    --------
    VolumeProjection : Project a named field with a fixed camera.

    Notes
    -----
    Select .volume on a scalar field from three contiguous Cartesian axes. A sum
    of masses remains a mass. For a line integral producing mass per area, select
    a density field before binding a projection. Slicing a plane returns an image
    plan.

    Examples
    --------
    Use a stellar snapshot sim at x = [0.25, 0.75, 1.5] kpc with y = z = 0.5 kpc
    and masses [1, 3, 5] Msol.

    >>> import numpy as np
    >>> from pynbodyext.calculate.bins.volumes import VolumePlan
    >>> from pynbodyext.calculate import Bin1D
    >>> x = Bin1D("x", edges=[0, 1, 2])
    >>> y = Bin1D("y", edges=[0, 1])
    >>> z = Bin1D("z", edges=[0, 1])
    >>> volume = (x @ y @ z)["mass.sum.density"].volume
    >>> assert isinstance(volume, VolumePlan)
    >>> np.testing.assert_allclose(volume.slice("z", 0)(sim).data, [[4, 5]])
    """

    signature_name = "pynbodyext.calculate.VolumePlan"

    @property
    def post(self) -> PostNamespace:
        """Access registered volume operations bound to this plan."""
        return PostNamespace(VolumePost.available, self)

    def smooth(self, sigma: float | UnitLike | SimArray, *, field: str = "values") -> VolumePlan:
        """Plan isotropic Gaussian smoothing of a field at the requested physical scale."""
        return VolumeSmooth(sigma, field)(self)

    def gradient(self, axis: str, *, field: str = "values") -> VolumePlan:
        """Plan a spatial derivative of the selected field along a Cartesian axis."""
        return VolumeGradient(axis, field)(self)

    def slice(self, axis: str, index: int, *, field: str = "values") -> ImagePlan:
        """Plan extraction of a single indexed plane perpendicular to the selected axis."""
        return VolumeSlice(axis, index, field)(self)

    def project(
        self, camera: Camera, *, field: str = "values", weight_field: str | None = None, statistic: str = "integral"
    ) -> ImagePlan:
        """Plan a camera projection of a volume field with the requested statistic and weights."""
        return VolumeProjection(camera, field, statistic, weight_field)(self)


@dataclass(frozen=True)
class AsVolumePlan(AsVolume, name="volume_plan"):
    def _node_type(self) -> type[VolumePlan]:
        return VolumePlan


class VolumeTransform(VolumePost[VolumeData]):
    """Define a volume operation that returns another Cartesian grid.

    Returns
    -------
    VolumeData
        A concrete transform returns a grid when applied to data. Binding a source
        returns a VolumePlan.

    See Also
    --------
    VolumeGradient : Replace a field by a physical derivative.

    Notes
    -----
    Implement process with a volume result and avoid modifying the read-only input
    arrays. Retain axis order and physical units or explicitly adjust them when
    the transformation changes dimensions.

    Examples
    --------
    Use a stellar snapshot sim at x = [0.25, 0.75, 1.5] kpc with y = z = 0.5 kpc
    and masses [1, 3, 5] Msol.

    >>> import numpy as np
    >>> from pynbodyext.calculate.bins.volumes import VolumeTransform, VolumeGradient
    >>> from pynbodyext.calculate import Bin1D
    >>> x = Bin1D("x", edges=[0, 1, 2])
    >>> y = Bin1D("y", edges=[0, 1])
    >>> z = Bin1D("z", edges=[0, 1])
    >>> volume = (x @ y @ z)["mass.sum.density"].volume
    >>> data = volume(sim)
    >>> op = VolumeGradient("x")
    >>> assert isinstance(op, VolumeTransform)
    >>> out = op.apply(data)
    >>> np.testing.assert_allclose(out["values"], 1)
    >>> np.testing.assert_allclose(data["values"][:, 0, 0], [4, 5])
    """

    def _node_type(self) -> type[VolumePlan]:
        return VolumePlan

    def __call__(self, source: CalculatorBase[Any, VolumeData]) -> VolumePlan:
        """Bind the volume transformation to a source calculator and return a chainable volume plan."""
        return cast("VolumePlan", super().__call__(source))


@dataclass(frozen=True)
class VolumeSmooth(VolumeTransform, name="smooth"):
    """Smooth a Cartesian scalar field with a Gaussian in physical distance.

    Parameters
    ----------
    sigma : length
        Nonnegative Gaussian standard deviation in kpc. Zero leaves values
        unchanged.
    field : str, default "values"
        Name of the scalar column in the volume.

    Returns
    -------
    VolumeData
        Applying the transform gives a new volume with the smoothed column in the
        original units.

    See Also
    --------
    VolumeGradient : Differentiate the resulting field.

    Notes
    -----
    Use a grid with uniform spacing along each axis for nonzero smoothing. Convert
    sigma to cell units separately per axis. Divide the filtered finite values by
    the filtered support. Periodic boundaries wrap. Original missing cells remain
    NaN.

    Examples
    --------
    Use a stellar snapshot sim at x = [0.25, 0.75, 1.5] kpc with y = z = 0.5 kpc
    and masses [1, 3, 5] Msol.

    >>> import numpy as np
    >>> from pynbodyext.calculate.bins.volumes import VolumeSmooth
    >>> from pynbodyext.calculate import Bin1D
    >>> x = Bin1D("x", edges=[0, 1, 2])
    >>> y = Bin1D("y", edges=[0, 1])
    >>> z = Bin1D("z", edges=[0, 1])
    >>> volume = (x @ y @ z)["mass.sum.density"].volume
    >>> data = volume(sim)
    >>> out = VolumeSmooth(0.5).apply(data)
    >>> a, b = out["values"][:, 0, 0]
    >>> assert 4 < a < b < 5
    >>> np.testing.assert_allclose(data["values"][:, 0, 0], [4, 5])
    """

    sigma: float | UnitLike | SimArray
    field: str = "values"

    def __post_init__(self) -> None:
        from ._volume_ops import _sigma_kpc

        object.__setattr__(self, "sigma", _sigma_kpc(self.sigma))

    def process(self, value: VolumeData) -> VolumeData:
        """Smooth the selected field with a physical Gaussian while retaining missing cells."""
        from ._volume_ops import smooth_volume

        return smooth_volume(value, self.sigma, self.field)


@dataclass(frozen=True)
class VolumeGradient(VolumeTransform, name="gradient"):
    """Compute one partial derivative at Cartesian cell centres per physical kpc.

    Parameters
    ----------
    axis : {"x", "y", "z"}
        Physical Cartesian axis, independent of storage order.
    field : str, default "values"
        Name of the scalar column in the volume.

    Returns
    -------
    VolumeData
        Applying this transform replaces the selected column in a new grid by a
        derivative in field units per kpc.

    See Also
    --------
    VolumeSmooth : Reduce small-scale fluctuations before differentiating.

    Notes
    -----
    Use at least two cells along the selected axis. Interior finite differences
    combine adjacent secant slopes using centre separations. Finite boundaries use
    one-sided differences, periodic boundaries wrap. Missing stencil values can
    invalidate the gradient.

    Examples
    --------
    Use a stellar snapshot sim at x = [0.25, 0.75, 1.5] kpc with y = z = 0.5 kpc
    and masses [1, 3, 5] Msol.

    >>> import numpy as np
    >>> from pynbodyext.calculate.bins.volumes import VolumeGradient
    >>> from pynbodyext.calculate import Bin1D
    >>> x = Bin1D("x", edges=[0, 1, 2])
    >>> y = Bin1D("y", edges=[0, 1])
    >>> z = Bin1D("z", edges=[0, 1])
    >>> volume = (x @ y @ z)["mass.sum.density"].volume
    >>> data = volume(sim)
    >>> out = VolumeGradient("x").apply(data)
    >>> np.testing.assert_allclose(out["values"].in_units("Msol kpc^-4"), 1)
    """

    axis: str
    field: str = "values"

    def process(self, value: VolumeData) -> VolumeData:
        """Differentiate a volume field along the selected physical axis in units per kpc."""
        from ._volume_ops import gradient_volume

        return gradient_volume(value, self.axis, self.field)


class _VolumeImage(VolumePost["ImageData"]):
    def _node_type(self) -> type[ImagePlan]:
        return ImagePlan

    def __call__(self, source: CalculatorBase[Any, VolumeData]) -> ImagePlan:
        """Bind a volume slice or projection to a source calculator as an image plan."""
        return cast("ImagePlan", super().__call__(source))


@dataclass(frozen=True)
class VolumeSlice(_VolumeImage, name="slice"):
    """Extract one Cartesian plane without integrating its thickness.

    Parameters
    ----------
    axis : {"x", "y", "z"}
        Physical Cartesian axis, independent of storage order.
    index : int
        Zero-based cell number along the selected dimension. Negative indices
        count from the end.
    field : str, default "values"
        Name of the scalar column in the volume.

    Returns
    -------
    ImageData
        Applying to a volume produces a copy of the plane in image order with
        original field units and kpc edges.

    See Also
    --------
    VolumeProjection : Integrate over a finite line of sight.

    Notes
    -----
    The remaining two axes retain their relative order as horizontal and vertical
    coordinates. Transpose their bin-order values to form image rows and columns.
    No multiplication by cell width is performed.

    Examples
    --------
    Use a stellar snapshot sim at x = [0.25, 0.75, 1.5] kpc with y = z = 0.5 kpc
    and masses [1, 3, 5] Msol.

    >>> import numpy as np
    >>> from pynbodyext.calculate.bins.volumes import VolumeSlice
    >>> from pynbodyext.calculate import Bin1D
    >>> x = Bin1D("x", edges=[0, 1, 2])
    >>> y = Bin1D("y", edges=[0, 1])
    >>> z = Bin1D("z", edges=[0, 1])
    >>> volume = (x @ y @ z)["mass.sum.density"].volume
    >>> data = volume(sim)
    >>> image = VolumeSlice("z", 0).apply(data)
    >>> np.testing.assert_allclose(image.data, [[4, 5]])
    >>> np.testing.assert_allclose(image.units.ratio("Msol kpc^-3"), 1)
    """

    axis: str
    index: int
    field: str = "values"

    def __post_init__(self) -> None:
        from ._volume_ops import _slice_index

        object.__setattr__(self, "index", _slice_index(self.index))

    def process(self, value: VolumeData) -> ImageData:
        """Extract one indexed plane as an oriented image without integrating along the slice axis."""
        from ._volume_ops import slice_volume

        return slice_volume(value, self.axis, self.index, self.field)


@dataclass(frozen=True)
class _FixedView:
    """Persist camera settings as tuples accepted by the signature codec."""

    camera: Camera | tuple[Any, ...]

    def __post_init__(self) -> None:
        if isinstance(self.camera, Camera):
            object.__setattr__(self, "camera", self.camera._recipe)
        elif not isinstance(self.camera, tuple):
            raise TypeError("Projection requires a Camera.")

    def _view(self) -> Camera:
        return Camera._from_recipe(cast("tuple[Any, ...]", self.camera))


@dataclass(frozen=True)
class VolumeProjection(_FixedView, _VolumeImage, name="project"):
    """Project a Cartesian scalar field through a fixed physical camera.

    Parameters
    ----------
    camera : Camera or tuple
        Physical detector for a finite ray through each pixel.
    field : str, default "values"
        Name of the scalar column in the volume.
    statistic : str, default "integral"
        Ray reduction, for example integral or mean.
    weight_field : str, optional
        Aligned nonnegative weight for supported statistics.

    Returns
    -------
    ImageData
        Applying to VolumeData yields an oriented image. An integral carries field
        units times kpc. A mean retains the field units.

    See Also
    --------
    VolumeSlice : Extract one cell layer without path weighting.

    Notes
    -----
    The integral sums the piecewise constant field times chord length in each
    intersected cell. A mean weights by traversed length and any specified
    weighting field. Use the same physical coordinate frame for grid and camera.

    Examples
    --------
    Use a stellar snapshot sim at x = [0.25, 0.75, 1.5] kpc with y = z = 0.5 kpc
    and masses [1, 3, 5] Msol.

    >>> import numpy as np
    >>> from pynbodyext.calculate.bins.volumes import VolumeProjection
    >>> from pynbodyext.calculate import Bin1D
    >>> x = Bin1D("x", edges=[0, 1, 2])
    >>> y = Bin1D("y", edges=[0, 1])
    >>> z = Bin1D("z", edges=[0, 1])
    >>> volume = (x @ y @ z)["mass.sum.density"].volume
    >>> data = volume(sim)
    >>> from pynbodyext import viz
    >>> camera = viz.Camera([1, 0.5, 0.5], [0, 0, 1], [2, 1], 1, [2, 1])
    >>> image = VolumeProjection(camera).apply(data)
    >>> np.testing.assert_allclose(image.data, [[4, 5]])
    >>> np.testing.assert_allclose(image.units.ratio("Msol kpc^-2"), 1)
    """

    field: str = "values"
    statistic: str = "integral"
    weight_field: str | None = None

    def process(self, value: VolumeData) -> ImageData:
        """Project the measured Cartesian field through the configured camera with optional weighting."""
        return value.project(self._view(), field=self.field, statistic=self.statistic, weight_field=self.weight_field)


@dataclass(frozen=True)
class VoronoiProjection(_FixedView, Post[VoronoiData, "ImageData"], name="voronoi_project"):
    """Project a scalar carried by detached Voronoi generators through a fixed camera.

    Parameters
    ----------
    camera : Camera or tuple
        Physical detector for a finite ray through each pixel.
    field : str, default "rho"
        Name of the scalar field at each site.
    statistic : str, default "integral"
        Ray reduction, for example integral or mean.
    weight_field : str, optional
        Aligned nonnegative weight for supported statistics.
    batch_size : int, default 4096
        Positive number of rays to process in a batch.

    Returns
    -------
    ImageData
        Applying to VoronoiData gives an oriented image in row and column order. A
        density integral gives column mass per area.

    See Also
    --------
    VolumeProjection : Use a Cartesian grid instead of nearest-site cells.

    Notes
    -----
    Each segment takes its value from the nearest site. Integrate by summing the
    product of field and physical segment length. The spatial index is rebuilt on
    demand from the detached sites. Reuse a scene for many camera requests.

    Examples
    --------
    Two generators at neighbouring unit cell centres have densities 4 and 5
    Msol/kpc³. Each vertical ray spans 1 kpc.

    >>> import numpy as np
    >>> from pynbodyext.calculate.bins.volumes import VoronoiProjection
    >>> from pynbodyext import viz
    >>> camera = viz.Camera([1, 0.5, 0.5], [0, 0, 1], [2, 1], 1, [2, 1])
    >>> from pynbody.array import SimArray
    >>> from pynbodyext.calculate.bins.voronoi import VoronoiData
    >>> sites = [[0.5, 0.5, 0.5], [1.5, 0.5, 0.5]]
    >>> mesh = VoronoiData.from_fields(sites, rho=SimArray([4.0, 5.0], "Msol kpc^-3"))
    >>> image = VoronoiProjection(camera).apply(mesh)
    >>> np.testing.assert_allclose(image.data, [[4, 5]])
    """

    field: str = "rho"
    statistic: str = "integral"
    weight_field: str | None = None
    batch_size: int = 4096

    def _node_type(self) -> type[ImagePlan]:
        return ImagePlan

    def __call__(self, source: CalculatorBase[Any, VoronoiData]) -> ImagePlan:
        """Bind the Voronoi camera projection to a source calculator as an image plan."""
        return cast("ImagePlan", super().__call__(source))

    def process(self, value: VoronoiData) -> ImageData:
        """Project a detached Voronoi field in ray batches using the configured camera and statistic."""
        if not isinstance(value, VoronoiData):
            raise TypeError("VoronoiProjection requires VoronoiData.")
        return value.project(
            self._view(),
            field=self.field,
            statistic=self.statistic,
            weight_field=self.weight_field,
            batch_size=self.batch_size,
        )


def _sampled_volume(
    model: Any, resolution: Any, edges: Any, name: str, conservative: bool | None, batch_size: int
) -> VolumeData:
    """Adapt the sampled physical grid without retaining a runtime mesh."""
    if (
        not isinstance(name, str)
        or not name.isidentifier()
        or name in ("axes", "edges", "include_rightmost", "periodic")
    ):
        raise ValueError("Supply an output field name distinct from the grid geometry.")
    data, xyz, periodic = model.cartesian(
        resolution=resolution, edges=edges, conservative=conservative, batch_size=batch_size
    )
    return VolumeData.from_arrays({name: data}, edges=xyz, periodic=periodic)


@dataclass(frozen=True)
class VoronoiResample(Post[VoronoiData, VolumeData], name="voronoi_resample"):
    """Bind an explicit interpolation or conservative mass remap to a measured mesh."""

    method: str
    resolution: Any
    edges: Any
    output: str
    field: str | None
    mass: str | None
    bounds: Any
    conservative: bool

    def __post_init__(self) -> None:
        if self.method not in ("natural_neighbor", "dtfe"):
            raise ValueError("Choose natural_neighbor or dtfe.")
        if (self.mass is not None and self.field is not None) or (self.conservative and self.mass is None):
            raise ValueError("Choose a scalar field or use a mass column for a conservative grid.")
        if not isinstance(self.conservative, bool):
            raise TypeError("conservative must be a Boolean.")
        for key in (self.output, self.field, self.mass):
            if key is not None and (not isinstance(key, str) or not key.isidentifier()):
                raise ValueError("Use field identifiers.")
        size, axes = _volume_backend().interpolation.grid_spec(self.resolution, self.edges)
        object.__setattr__(self, "resolution", size)
        object.__setattr__(self, "edges", axes)
        if self.bounds is not None:
            box = lengths_in_kpc(self.bounds)
            if self.method == "dtfe" or box.shape != (2, 3) or np.any(box[0] >= box[1]):
                raise ValueError("Supply increasing finite bounds only for natural neighbors.")
            object.__setattr__(self, "bounds", tuple(tuple(v.tolist()) for v in box))

    def _node_type(self) -> type[VolumePlan]:
        return VolumePlan

    def process(self, value: VoronoiData) -> VolumeData:
        """Interpolate one Voronoi field onto Cartesian cells with optional conservation correction."""
        if not isinstance(value, VoronoiData):
            raise TypeError("VoronoiResample requires a VoronoiData measurement.")
        model = _volume_backend().MeshInterpolator(
            value.scene(), method=self.method, field=self.field, mass=self.mass, bounds=self.bounds
        )
        return _sampled_volume(model, self.resolution, self.edges, self.output, self.conservative, 4096)


def _sampled_fields(model: Any, resolution: Any, edges: Any, conservative: bool | None, batch_size: int) -> VolumeData:
    """Detach all output columns on the same Cartesian grid."""
    columns, xyz, periodic = model.cartesian(
        resolution=resolution, edges=edges, conservative=conservative, batch_size=batch_size
    )
    return VolumeData.from_arrays(columns, edges=xyz, periodic=periodic)


_FieldSpec = Mapping[str, str] | Sequence[str] | tuple[tuple[str, str], ...] | None


@dataclass(frozen=True)
class VoronoiResampleFields(Post[VoronoiData, VolumeData], name="voronoi_resample_fields"):
    """Bind named point samples and mass densities to one replayable volume."""

    method: str
    resolution: Any
    edges: Any
    fields: _FieldSpec
    masses: _FieldSpec
    bounds: Any
    conservative: bool

    def __post_init__(self) -> None:
        if self.method not in ("natural_neighbor", "dtfe"):
            raise ValueError("Choose natural_neighbor or dtfe.")
        if not isinstance(self.conservative, bool):
            raise TypeError("conservative must be a Boolean.")
        interpolation = _volume_backend().interpolation
        fields, masses = interpolation.field_spec(self.fields, self.masses)
        if self.conservative and not masses:
            raise ValueError("A conservative grid requires at least one mass column.")
        # Keep the requested output order through the key-sorting signature codec.
        object.__setattr__(self, "fields", fields)
        object.__setattr__(self, "masses", masses)
        size, axes = interpolation.grid_spec(self.resolution, self.edges)
        object.__setattr__(self, "resolution", size)
        object.__setattr__(self, "edges", axes)
        if self.bounds is not None:
            box = lengths_in_kpc(self.bounds)
            if self.method == "dtfe" or box.shape != (2, 3) or np.any(box[0] >= box[1]):
                raise ValueError("Supply increasing finite bounds only for natural neighbors.")
            object.__setattr__(self, "bounds", tuple(tuple(v.tolist()) for v in box))

    def _node_type(self) -> type[VolumePlan]:
        return VolumePlan

    def process(self, value: VoronoiData) -> VolumeData:
        """Resample several Voronoi fields together on shared Cartesian cells with optional conservation."""
        if not isinstance(value, VoronoiData):
            raise TypeError("VoronoiResampleFields requires a VoronoiData measurement.")
        model = _volume_backend().MeshFields(
            value.scene(), method=self.method, fields=self.fields, masses=self.masses, bounds=self.bounds
        )
        return _sampled_fields(model, self.resolution, self.edges, self.conservative, 4096)
