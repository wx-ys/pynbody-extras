"""Adapt bins, physical arrays, simulation particles and stored results to a common scene."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import cached_property
from typing import Any, cast, overload

import numpy as np
from pynbody.snapshot import SimSnap

from pynbodyext.calculate import (
    Bin1D,
    Bin3D,
    BinND,
    BinNDResult,
    BinsArray,
    CalculatorBase,
    Field2D,
    Field3D,
    FieldJob,
    ImagePlan,
    MapJob,
    Observation,
    ObservationPlan,
    RenderPlan,
    Result,
    SavedBins,
    View,  # noqa: TC001 - public annotations
    VolumeData,
    VolumePlan,
    VoronoiData,
    view,
)
from pynbodyext.calculate.bins._viz_arrays import column, unwrapped
from pynbodyext.calculate.bins.volumes import VoronoiResample, VoronoiResampleFields, _sampled_fields
from pynbodyext.imaging.image import ImageData
from pynbodyext.imaging.volume import (
    Camera,
    CameraSample,
    CameraTimeline,
    JointScene,
    MeshFields,
    MeshIndex,
    MeshInterpolator,
    MultibandImage,
    RenderResult,
    TransferFunction,
    VoronoiVolume,
)
from pynbodyext.properties import VoronoiMeasurement
from pynbodyext.util.camera import _check_mask, _coordinates

from .leaves import LeafVolume

__all__ = ["Scene", "grid", "image", "interpolate", "observe_timeline", "prepare_mesh", "resample", "scene"]

_RECIPE_BATCH_ERROR = "Specify batch_size on a measured scene. Recipes use automatic batching."


def _select(source: Any, key: Any) -> Any:
    """Unwrap a saved result or select a typed field before considering raw arrays."""
    if isinstance(source, Result):
        source = source.value
    if isinstance(source, (BinND, BinNDResult, SavedBins)):
        if key is None:
            raise ValueError("Choose a bin column with key=...")
        return source[key]
    if key is None:
        return source
    if isinstance(source, (Observation, ObservationPlan)):
        # Named scientific maps keep precedence over identically named RGB bands.
        try:
            return source.image(key)
        except KeyError:
            if isinstance(source, RenderPlan) or (isinstance(source, Observation) and source.bands is not None):
                return source.band(key)
            raise
    if isinstance(source, RenderResult):
        source = source.multiband()
    if isinstance(source, MultibandImage):
        return source[key]
    raise TypeError("Only a binned source, observation or multiband image takes a selection key.")


def _check_options(options: Mapping[str, Any]) -> None:
    if options:
        raise TypeError("Geometry, units and masks can only be supplied for new arrays.")


def grid(source: Any, *, key: Any = None, **options: Any) -> VolumeData | VolumePlan:
    """Return a VolumePlan from a selected Bin3D recipe, or VolumeData from measured fields.

    Arrays use VolumeData.from_arrays options. Supply edges in array-axis order.
    For multiple fields use a mapping from column name to array. Mappings
    of measured Field3D columns use their existing common physical geometry.
    """
    source = _select(source, key)
    if isinstance(source, (Field3D, VolumePlan, VolumeData, FieldJob)):
        _check_options(options)
        if isinstance(source, (VolumeData, VolumePlan)):
            return source
        if isinstance(source, FieldJob) and (
            not isinstance(source.source, BinND) or len(source.source.axes_specs) != 3
        ):
            raise TypeError("Select a three-dimensional bin column.")
        return source.volume
    if isinstance(source, (CalculatorBase, BinsArray, ImageData, VoronoiData, Observation, MultibandImage, SimSnap)):
        raise TypeError("A Cartesian grid requires a scalar 3-D field.")
    if isinstance(source, Mapping) and any(isinstance(a, BinsArray) for a in source.values()):
        periodic = options.pop("periodic", False)
        _check_options(options)
        return VolumeData.from_fields(periodic=periodic, **source)
    if "edges" not in options:
        raise ValueError("Supply physical edges in array-axis order.")
    return VolumeData.from_arrays(source, **options)


def _array_image(
    value: Any,
    *,
    axes: Sequence[str] = ("y", "x"),
    edges: Any = None,
    units: Any = None,
    mask: Any = None,
    **geometry: Any,
) -> ImageData:
    if tuple(axes) not in (("x", "y"), ("y", "x")):
        raise ValueError("Supply image axes in input order, ('y', 'x') or ('x', 'y').")
    shape = np.shape(value)
    if len(shape) != 2:
        raise ValueError("An image requires a two-dimensional scalar array.")
    data, label = column(value, units, mask, shape, physical=False)
    if edges is not None:
        if len(edges) != 2 or "x_edges" in geometry or "y_edges" in geometry:
            raise ValueError("Supply exactly two edge vectors in array-axis order.")
        geometry.update({f"{axis}_edges": edge for axis, edge in zip(axes, edges, strict=True)})
    for axis in "xy":
        key = f"{axis}_edges"
        if key in geometry:
            if np.ma.is_masked(geometry[key]):
                raise ValueError("Image edges cannot be masked.")
            boundary = unwrapped(geometry[key])
            if hasattr(boundary, "units"):
                unit = geometry.setdefault(f"{axis}_units", boundary.units)
                if unit != boundary.units:
                    boundary = boundary.in_units(unit)
            geometry[key] = np.array(boundary, copy=True)
    raw = unwrapped(value)
    if hasattr(raw, "conversion_context"):
        geometry.setdefault("conversion_context", raw.conversion_context())
    return ImageData(data.T if axes[0] == "x" else data, units=label, **geometry)


def image(source: Any, *, key: Any = None, **options: Any) -> ImageData | ImagePlan:
    """Adapt a scalar array, Bin2D field or named multiband channel to ImageData or ImagePlan.

    Plain 2-D arrays have rows y and columns x by default. Set axes=("x", "y")
    for an array in bin order. Optional edges and a Boolean mask use the
    same order as the input array. Bin fields carry their own geometry.
    For observations and plans, key selects a map first, then a linear band.
    """
    source = _select(source, key)
    if isinstance(source, (Field2D, MapJob, ImageData, ImagePlan)):
        _check_options(options)
        return source if isinstance(source, (ImageData, ImagePlan)) else source.image
    if isinstance(source, (RenderResult, MultibandImage, Observation, ObservationPlan)):
        raise ValueError("Choose an image or band with key=...")
    if isinstance(source, (CalculatorBase, BinsArray, VolumeData, VoronoiData, SimSnap)):
        raise TypeError("Select a two-dimensional scalar field or project a volume first.")
    return _array_image(source, **options)


def _axes(center: Any, width: Any, resolution: Any) -> tuple[Bin1D, ...]:
    point = _coordinates(center, "kpc")
    side = _coordinates(width, "kpc")
    if side.ndim == 0:
        side = np.repeat(side, 3)
    _check_mask(resolution)
    size = np.asarray(resolution)
    if size.ndim == 0:
        size = np.repeat(size, 3)
    if point.shape != (3,) or side.shape != (3,) or np.any(side <= 0):
        raise ValueError("Supply an xyz center and a positive width or three positive widths.")
    if size.shape != (3,) or size.dtype.kind not in "iu" or np.any(size <= 0):
        raise ValueError("Provide a positive integer resolution or three positive integers.")
    return tuple(
        Bin1D(axis, f"{c - w / 2} kpc", f"{c + w / 2} kpc", int(n))
        for axis, c, w, n in zip("xyz", point, side, size, strict=True)
    )


@dataclass(frozen=True, eq=False)
class Scene:
    """A selected value or calculator. Create one with scene(source, key=...)."""

    source: Any

    @cached_property
    def _backend(self) -> Any:
        # Build an index only when the first view requires it. Reuse that
        # snapshot of the sites and fields until the caller creates a new scene.
        return self.source.scene() if isinstance(self.source, VoronoiData) else self.source

    def _recipe(self, *, explicit_batch: bool) -> CalculatorBase[Any, Any] | None:
        if not isinstance(self.source, CalculatorBase) or isinstance(self.source, (ImagePlan, ObservationPlan)):
            return None
        if explicit_batch:
            raise TypeError(_RECIPE_BATCH_ERROR)
        return self.source

    def prepare_mesh(self, *, method: str, bounds: Any = None, workers: int = 1) -> MeshIndex:
        """Reuse the gas geometry across field bindings on this measured scene."""
        gas = self._backend.gas if isinstance(self._backend, JointScene) else self._backend
        if not isinstance(gas, VoronoiVolume):
            raise TypeError("Supply a measured Voronoi source for interpolation.")
        return MeshIndex(gas, method=method, bounds=bounds, workers=workers)

    def interpolate(
        self,
        *,
        method: str,
        field: str | None = None,
        mass: str | None = None,
        fields: Any = None,
        masses: Any = None,
        bounds: Any = None,
    ) -> MeshInterpolator | MeshFields:
        """Prepare one sampler or bind multiple columns to the same geometry."""
        return self.prepare_mesh(method=method, bounds=bounds).interpolate(
            field=field, mass=mass, fields=fields, masses=masses
        )

    def resample(self, **options: Any) -> VolumeData | VolumePlan:
        """Resample the gas as a Cartesian volume or bind a replayable volume recipe."""
        return resample(self, **options)

    def grid(
        self,
        *,
        width: Any,
        resolution: Any,
        center: Any = (0, 0, 0),
        method: str = "cic",
        field: str = "mass",
        weight_field: str | None = None,
        smooth_field: str = "smooth",
        periodic: bool = False,
    ) -> Scene:
        """Deposit the selected particles in a physical xyz box. Bare lengths are in kpc.

        With no weight field, divide the deposited sum by cell volume.
        With weights, store the weighted mean. Periodicity applies only to
        particle deposition. The resulting volume has finite ray boundaries.
        """
        if not isinstance(self.source, SimSnap):
            raise TypeError("Particle deposition requires a live particle selection.")
        cube = Bin3D(*_axes(center, width, resolution))
        query = cube.queries.deposit(
            field, method=method, smooth_field=smooth_field, weight_field=weight_field, periodic=periodic
        )
        selected = query.density if weight_field is None else query.values
        return Scene(cube[selected].volume(self.source))

    def voronoi(self, fields: Sequence[str] = ("rho",), *, boxsize: Any = None) -> Scene:
        """Measure a gas selection with explicit periods and defer spatial indexing."""
        if not isinstance(self.source, SimSnap):
            raise TypeError("Measuring Voronoi generators requires a live gas selection.")
        return Scene(VoronoiMeasurement(fields, boxsize=boxsize)(self.source))

    def image(self, *, key: Any = None) -> ImagePlan | ImageData:
        """Return an image or plan ready for ImagePost."""
        return image(self.source, key=key)

    def slice(self, axis: str, index: int, *, field: str = "values") -> ImageData | ImagePlan:
        """Select a Cartesian cell plane with the existing VolumePost."""
        source = self.source.gas if isinstance(self.source, JointScene) else self.source
        if not isinstance(source, (VolumeData, VolumePlan)):
            raise TypeError("A cell slice requires a Cartesian volume or volume recipe.")
        return source.slice(axis, index, field=field)

    def project(self, camera: Camera, **options: Any) -> ImageData | ImagePlan:
        """Integrate a scalar through a physical camera, or bind its ImagePlan."""
        if isinstance(self.source, VoronoiData):
            options.setdefault("field", "rho")
        source = self._backend.gas if isinstance(self._backend, JointScene) else self._backend
        if not isinstance(source, (VolumeData, VolumePlan, VoronoiMeasurement, VoronoiVolume, LeafVolume)):
            raise TypeError("Projection requires a Cartesian volume, leaf grid or Voronoi source.")
        return source.project(camera, **options)

    @overload
    def render(
        self, camera: Camera, transfer: TransferFunction, *, batch_size: int, **options: Any
    ) -> RenderResult: ...

    @overload
    def render(self, camera: Camera, transfer: TransferFunction, **options: Any) -> RenderResult | ObservationPlan: ...

    def render(self, camera: Camera, transfer: TransferFunction, **options: Any) -> RenderResult | ObservationPlan:
        """Render an eager frame or bind a render request to a volume calculator."""
        if (recipe := self._recipe(explicit_batch="batch_size" in options)) is not None:
            return view(camera).render(transfer, **options)(recipe)
        if not isinstance(self._backend, (VolumeData, VoronoiVolume, LeafVolume, JointScene)):
            raise TypeError("Rendering requires a measured volume, joint scene or volume recipe.")
        return self._backend.render(camera, transfer, **options)

    def observe(self, request: View, *, batch_size: int | None = None) -> Observation | ObservationPlan:
        """Bind a recipe or observe a measured volume with optional ray batching."""
        if (recipe := self._recipe(explicit_batch=batch_size is not None)) is not None:
            return request(recipe)
        size = 4096 if batch_size is None else batch_size
        if isinstance(self._backend, LeafVolume):
            return self._backend.observe(request, batch_size=size)
        if not isinstance(self._backend, (VolumeData, VoronoiVolume, JointScene)):
            raise TypeError("An observation requires a volume or volume recipe.")
        return request.apply(self._backend, batch_size=size)


def scene(source: Any, *, key: Any = None, **options: Any) -> Scene:
    """Normalize an array, measured result, calculator or particle selection into a scene.

    Select a Bin2D or Bin3D column with key=. A plain 3-D array requires
    physical edges. Inputs that already carry geometry retain their own axes.
    """
    source = _select(source, key)
    if isinstance(source, Scene):
        _check_options(options)
        return source
    if (
        isinstance(source, Mapping)
        and {"first_child", "leaf_index", "node_center", "leaf_node", "volume"} <= source.keys()
    ):
        source = LeafVolume(source)
    if isinstance(source, (MapJob, Field2D, ImagePlan, ImageData)):
        return Scene(image(source, **options))
    if isinstance(source, (Field3D, FieldJob, VolumePlan, VolumeData)):
        return Scene(grid(source, **options))
    if isinstance(
        source,
        (
            SimSnap,
            VoronoiData,
            VoronoiVolume,
            LeafVolume,
            JointScene,
            CalculatorBase,
            MultibandImage,
            RenderResult,
            Observation,
        ),
    ):
        _check_options(options)
        return Scene(source)
    if isinstance(source, (np.ndarray, list, tuple)) and np.ndim(source) == 2:
        return Scene(image(source, **options))
    if isinstance(source, (np.ndarray, list, tuple, Mapping)):
        return Scene(grid(source, **options))
    raise TypeError("Supply a particle selection, measured field, calculator or numerical array.")


def prepare_mesh(source: Any, *, method: str, bounds: Any = None, workers: int = 1) -> MeshIndex:
    """Prepare a measured geometry. Parallel periodic DTFE blocks use extra working memory."""
    return scene(source).prepare_mesh(method=method, bounds=bounds, workers=workers)


def interpolate(
    source: Any,
    *,
    method: str | None = None,
    field: str | None = None,
    mass: str | None = None,
    fields: Any = None,
    masses: Any = None,
    bounds: Any = None,
) -> MeshInterpolator | MeshFields:
    """Bind scalar fields or densities on measured or previously prepared geometry.

    Use field or mass for a single sampler. For joint sampling pass fields
    and/or masses as names, sequences or mappings from output to source.
    The returned MeshFields supports sample(points) and selection by name.
    """
    if isinstance(source, MeshIndex):
        if method is not None or bounds is not None:
            raise ValueError("The prepared mesh already specifies its method and bounds.")
        geometry = source
    else:
        if method is None:
            raise ValueError("Choose natural_neighbor or dtfe.")
        geometry = prepare_mesh(source, method=method, bounds=bounds)
    return geometry.interpolate(field=field, mass=mass, fields=fields, masses=masses)


def _grid_model(
    source: Any,
    *,
    method: str | None,
    field: str | None,
    mass: str | None,
    fields: Any,
    masses: Any,
    bounds: Any,
    name: str,
) -> MeshFields:
    if isinstance(source, (MeshInterpolator, MeshFields)):
        if any(x is not None for x in (method, field, mass, fields, masses, bounds)):
            raise ValueError("The prepared sampler already specifies the method, input columns and bounds.")
        model = source
    else:
        model = interpolate(source, method=method, field=field, mass=mass, fields=fields, masses=masses, bounds=bounds)
    if isinstance(model, MeshInterpolator):
        return model.as_fields(name)
    if name != "values":
        raise ValueError("Use a mapping to specify output names for multiple fields.")
    return model


def resample(
    source: Any,
    *,
    method: str | None = None,
    field: str | None = None,
    mass: str | None = None,
    fields: Any = None,
    masses: Any = None,
    bounds: Any = None,
    resolution: Any = None,
    edges: Any = None,
    name: str = "values",
    conservative: bool | None = None,
    batch_size: int | None = None,
) -> VolumeData | VolumePlan:
    """Build a Cartesian volume from a measured mesh, prepared sampler or Calculator.

    Each selected mass is conservative by default and requires the entire
    domain. All scalar fields are sampled at centers. Use write_grid to
    stream the target to disk instead of materializing it in memory.
    """
    if not isinstance(source, (MeshInterpolator, MeshIndex, MeshFields)):
        source = scene(source)
        if isinstance(source.source, CalculatorBase):
            if method is None:
                raise ValueError("Choose natural_neighbor or dtfe.")
            if batch_size is not None:
                raise TypeError(_RECIPE_BATCH_ERROR)
            if fields is not None or masses is not None:
                if field is not None or mass is not None or name != "values":
                    raise ValueError("Do not combine fields/masses with field, mass or name.")
                policy = bool(masses) if conservative is None else conservative
                many = VoronoiResampleFields(method, resolution, edges, fields, masses, bounds, policy)
                return cast("VolumePlan", many(source.source))
            policy = mass is not None if conservative is None else conservative
            op = VoronoiResample(method, resolution, edges, name, field, mass, bounds, policy)
            return cast("VolumePlan", op(source.source))
    model = _grid_model(
        source, method=method, field=field, mass=mass, fields=fields, masses=masses, bounds=bounds, name=name
    )
    return _sampled_fields(model, resolution, edges, conservative, 4096 if batch_size is None else batch_size)


def observe_timeline(
    timeline: CameraTimeline, request: View, *, batch_size: int = 4096
) -> Iterator[tuple[CameraSample, Observation]]:
    """Observe exact timed volumes using each scheduled pose and a common View template.

    The returned pairs retain physical time and snapshot indices. Display
    blends are skipped. Use timeline.render for the complete display stream.
    Loaders must supply measured scenes in a common coordinate system.
    """
    if not isinstance(timeline, CameraTimeline) or not isinstance(request, View):
        raise TypeError("Supply a CameraTimeline and a View.")
    for sample, source in timeline.snapshots():
        current = replace(request, camera=sample.camera)
        result = scene(source).observe(current, batch_size=batch_size)
        if not isinstance(result, Observation):
            raise TypeError("A timeline requires measured volumes.")
        del source
        yield sample, result
