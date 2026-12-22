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

from ._gas_maps import _edges_kpc
from ._values import _array, _unit
from .arrays import Field3D
from .images import ImagePlan, ProjectionImage, image_type  # noqa: F401 - resolve deferred image annotations
from .voronoi import VoronoiData  # noqa: TC001 - public annotations

if TYPE_CHECKING:
    from pynbodyext.plot.image import ImageData
    from pynbodyext.plot.volume import RenderResult, StellarLayer, TransferFunction
else:
    from typing import ForwardRef

    ImageData = ForwardRef("image_type()")
    RenderResult = ForwardRef("_volume_plot().RenderResult")
    StellarLayer = ForwardRef("_volume_plot().StellarLayer")
    TransferFunction = ForwardRef("_volume_plot().TransferFunction")


def _volume_plot() -> Any:
    from pynbodyext.plot import volume

    return volume


T_co = TypeVar("T_co", covariant=True)


class _ObservationRequest(Protocol[T_co]):
    def apply(self, value: VolumeData, /) -> T_co: ...


class VolumeData(Measurement):
    """A particle-free grid in bin order with kpc edges and physical scalar fields.

    The selected field is stored under the key "values". Use from_fields
    to choose all column names. A mass sum remains a mass sum. For a
    column density, project a density field instead.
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
        """Copy named fields on a common grid. Set periodic to repeat this box when tracing."""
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
        """Differentiate a field along one named Cartesian direction."""
        return VolumeGradient(axis, field).apply(self)

    def slice(self, axis: str, index: int, *, field: str = "values") -> ImageData:
        """Extract an oriented plane at one cell index."""
        return VolumeSlice(axis, index, field).apply(self)

    def project(
        self, camera: Camera, *, field: str = "values", weight_field: str | None = None, statistic: str = "integral"
    ) -> ImageData:
        """Project one scalar statistic. Weights affect moments, leaving the integral unchanged."""
        from pynbodyext.util.rays import project_grid

        if statistic in ("std", "minimum"):
            from pynbodyext.plot.volume._observation import observe

            spec = (statistic, statistic, field, weight_field)
            images, _ = observe(self, camera, (spec,), None, None, 4096)
            return images[statistic]
        maps = project_grid(self, camera, field=field, weight_field=weight_field)
        return ProjectionImage(statistic).apply(maps)

    def render(
        self, camera: Camera, transfer: TransferFunction, *, batch_size: int = 4096, stars: StellarLayer | None = None
    ) -> RenderResult:
        """Render gas and optional stellar point sources with the shared scientific camera."""
        return _volume_plot().render(self, camera, transfer, batch_size=batch_size, stars=stars)


def _restore_multiband(pairs: tuple[tuple[str, ImageData], ...]) -> Any:
    # Store ordered pairs because the portable dict codec sorts keys.
    bands = dict(pairs)
    if len(bands) != len(pairs):
        raise ValueError("Cannot restore duplicate band names.")
    return _volume_plot().MultibandImage(bands)


register_node_factory("multiband_v1", _restore_multiband)
register_node_factory("volume_type", lambda: VolumeData)


@dataclass(frozen=True)
class AsVolume(Post[Field3D, VolumeData], name="as_volume"):
    """Replay the original generic BoundPost exported before VolumePlan."""

    def process(self, value: Field3D) -> VolumeData:
        return value.volume


T = TypeVar("T")


class VolumePost(Post[VolumeData, T], Generic[T]):
    """A reusable measurement on a detached Cartesian grid."""

    family = "volume"

    def apply(self, value: VolumeData) -> T:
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
    """A replayable volume that can feed other volume or image operations."""

    signature_name = "pynbodyext.calculate.VolumePlan"

    @property
    def post(self) -> PostNamespace:
        return PostNamespace(VolumePost.available, self)

    def smooth(self, sigma: float | UnitLike | SimArray, *, field: str = "values") -> VolumePlan:
        return VolumeSmooth(sigma, field)(self)

    def gradient(self, axis: str, *, field: str = "values") -> VolumePlan:
        return VolumeGradient(axis, field)(self)

    def slice(self, axis: str, index: int, *, field: str = "values") -> ImagePlan:
        return VolumeSlice(axis, index, field)(self)

    def project(
        self, camera: Camera, *, field: str = "values", weight_field: str | None = None, statistic: str = "integral"
    ) -> ImagePlan:
        return VolumeProjection(camera, field, statistic, weight_field)(self)


@dataclass(frozen=True)
class AsVolumePlan(AsVolume, name="volume_plan"):
    def _node_type(self) -> type[VolumePlan]:
        return VolumePlan


class VolumeTransform(VolumePost[VolumeData]):
    """A VolumePost that returns another grid."""

    def _node_type(self) -> type[VolumePlan]:
        return VolumePlan

    def __call__(self, source: CalculatorBase[Any, VolumeData]) -> VolumePlan:
        return cast("VolumePlan", super().__call__(source))


@dataclass(frozen=True)
class VolumeSmooth(VolumeTransform, name="smooth"):
    """Smooth a scalar field with a Gaussian of physical standard deviation sigma."""

    sigma: float | UnitLike | SimArray
    field: str = "values"

    def __post_init__(self) -> None:
        from ._volume_ops import _sigma_kpc

        object.__setattr__(self, "sigma", _sigma_kpc(self.sigma))

    def process(self, value: VolumeData) -> VolumeData:
        from ._volume_ops import smooth_volume

        return smooth_volume(value, self.sigma, self.field)


@dataclass(frozen=True)
class VolumeGradient(VolumeTransform, name="gradient"):
    """Replace a scalar column with its partial derivative per kpc."""

    axis: str
    field: str = "values"

    def process(self, value: VolumeData) -> VolumeData:
        from ._volume_ops import gradient_volume

        return gradient_volume(value, self.axis, self.field)


class _VolumeImage(VolumePost["ImageData"]):
    def _node_type(self) -> type[ImagePlan]:
        return ImagePlan

    def __call__(self, source: CalculatorBase[Any, VolumeData]) -> ImagePlan:
        return cast("ImagePlan", super().__call__(source))


@dataclass(frozen=True)
class VolumeSlice(_VolumeImage, name="slice"):
    """Select one Cartesian plane without integrating its thickness."""

    axis: str
    index: int
    field: str = "values"

    def __post_init__(self) -> None:
        from ._volume_ops import _slice_index

        object.__setattr__(self, "index", _slice_index(self.index))

    def process(self, value: VolumeData) -> ImageData:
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
    """Project a Cartesian scalar field through a fixed physical camera."""

    field: str = "values"
    statistic: str = "integral"
    weight_field: str | None = None

    def process(self, value: VolumeData) -> ImageData:
        return value.project(self._view(), field=self.field, statistic=self.statistic, weight_field=self.weight_field)


@dataclass(frozen=True)
class VoronoiProjection(_FixedView, Post[VoronoiData, "ImageData"], name="voronoi_project"):
    """Rebuild a detached gas scene only when its image is requested."""

    field: str = "rho"
    statistic: str = "integral"
    weight_field: str | None = None
    batch_size: int = 4096

    def _node_type(self) -> type[ImagePlan]:
        return ImagePlan

    def __call__(self, source: CalculatorBase[Any, VoronoiData]) -> ImagePlan:
        return cast("ImagePlan", super().__call__(source))

    def process(self, value: VoronoiData) -> ImageData:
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
        size, axes = _volume_plot().interpolation.grid_spec(self.resolution, self.edges)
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
        if not isinstance(value, VoronoiData):
            raise TypeError("VoronoiResample requires a VoronoiData measurement.")
        model = _volume_plot().MeshInterpolator(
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
        interpolation = _volume_plot().interpolation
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
        if not isinstance(value, VoronoiData):
            raise TypeError("VoronoiResampleFields requires a VoronoiData measurement.")
        model = _volume_plot().MeshFields(
            value.scene(), method=self.method, fields=self.fields, masses=self.masses, bounds=self.bounds
        )
        return _sampled_fields(model, self.resolution, self.edges, self.conservative, 4096)
