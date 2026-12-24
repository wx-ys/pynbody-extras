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
from .sph_camera import _SPHVolume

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

    Parameters
    ----------
    source : object
        Scalar 3-D array, field mapping, selected bin column or Cartesian volume
        plan.
    key : str, optional
        Bin query or output name. Required for unselected bins.
    **options : keyword arguments
        Supply edges, axis names (default xyz), units, mask and optional
        periodicity.

    Returns
    -------
    VolumeData or VolumePlan
        Scalar columns retaining the declared axis order and units, or a
        calculator measuring those columns.

    See Also
    --------
    scene : Bind camera projections to a measured or planned volume.

    Notes
    -----
    Arrays use VolumeData.from_arrays options. Supply edges in array-axis order.
    For multiple fields use a mapping from column name to array. Mappings
    of measured Field3D columns use their existing common physical geometry.

    Use one more edge than cells per axis. Bare lengths are kpc. The adapter copies
    new arrays and maps masked samples to NaN. Camera integration happens later.

    Examples
    --------
    Supply a zyx temperature cube with a single 2 kpc layer.

    >>> from pynbodyext import viz
    >>> import numpy as np
    >>> a = np.full((1, 2, 3), 40.0)
    >>> v = viz.grid(a, axes=("z", "y", "x"), edges=([0, 2], [0, 1, 2], [0, 1, 2, 3]), units="K")
    >>> assert v.axes == ("z", "y", "x") and v["values"].shape == (1, 2, 3)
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

    Parameters
    ----------
    source : object
        Scalar 2-D array, bin column, measured image, observation or compatible
        plan.
    key : str, optional
        Bin query or output name. Required for unselected bins.
    **options : keyword arguments
        For new arrays, declare axes, edges in dimension order, units and a mask.

    Returns
    -------
    ImageData or ImagePlan
        Measured pixels in [y, x] order with field units and available edges, or
        a calculator producing those pixels.

    See Also
    --------
    grid : Adapt a 3-D array before projecting it.

    Notes
    -----
    Plain 2-D arrays have rows y and columns x by default. Set axes=("x", "y")
    for an array in bin order. Optional edges and a Boolean mask use the
    same order as the input array. Bin fields carry their own geometry.
    For observations and plans, key selects a map first, then a linear band.

    Masked samples become NaN. No display stretch, deposition or integration is
    applied.

    Examples
    --------
    Read bin-ordered temperature data in K with two x and three y cells.

    >>> from pynbodyext import viz
    >>> m = viz.image([[1, 2, 3], [4, 5, 6]], axes=("x", "y"), units="K")
    >>> assert m.data.shape == (3, 2) and m.data[2, 1] == 6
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
    """Keep one selected source for repeated camera measurements or calculator recipes.

    Attributes
    ----------
    source : object
        Selected image, volume, observation, calculator or live particle view.

    See Also
    --------
    scene : Resolve a bin key or wrap raw arrays.

    Notes
    -----
    Wrap the selected object via scene(). Reuse a measured volume across cameras. A
    mesh index is built lazily, so rebuild the scene after changing its inputs.
    Choose sph, grid or voronoi before observing a live gas selection.

    Examples
    --------
    Use a measured volume with two layers of density 1 and 3 along +z. Let cam span
    both layers.

    >>> from pynbodyext import viz
    >>> import numpy as np
    >>> s = viz.scene(volume)
    >>> m = s.observe(viz.view(cam).mean("rho", name="density"))
    >>> assert s.source is volume and np.allclose(m.image("density").data, 2)
    """

    source: Any

    @cached_property
    def _backend(self) -> Any:
        # Build an index only when the first view requires it. Reuse that
        # snapshot of the sites and fields until the caller creates a new scene.
        return self.source.scene() if isinstance(self.source, VoronoiData) else self.source

    @property
    def _overlapping_kernels(self) -> bool:
        """Overlapping particle contributions have no ordered geometric segments."""
        return isinstance(self._backend, _SPHVolume)

    def _check_exploration(self, request: View) -> None:
        """Require measured sources and reject unsupported outputs before starting a session."""
        if self._overlapping_kernels:
            self._backend.validate(request)
        elif not isinstance(self._backend, (VolumeData, VoronoiVolume, JointScene, LeafVolume)):
            raise TypeError("Supply a measured volume, mesh or SPH scene. An image alone cannot be rotated.")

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
        """Deposit the selected particles in a physical xyz box.

        Bare lengths are in kpc.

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

    def sph(self, fields: Sequence[str] = ("rho",), *, smooth: str = "smooth") -> Scene:
        """Integrate gas particle kernels over the finite rays of a physical camera.

        Start from a gas selection or a mapping with pos (N, 3), mass, rho
        and a smoothing length per particle. Bare values use physical kpc,
        Msol and Msol kpc^-3. Unwrap periodic images and select the velocity
        frame before measuring. Reading a live field can trigger derivation.

        Parameters
        ----------
        fields : sequence of str, default ("rho",)
            Scalar columns to copy. Density is always available. For a vector
            select its three Cartesian fields and declare them in View.vector.
        smooth : str, default "smooth"
            Positive smoothing length field h, with cubic spline support 2h.

        Returns
        -------
        Scene
            Detached gas source. Use project for one ImageData or observe
            for an Observation of several maps, each indexed as [y, x].

        See Also
        --------
        grid : Deposit to a Cartesian volume for ordered rendering.
        pynbodyext.properties.Sightline : Inspect one gas sightline.

        Notes
        -----
        Each sample contributes (mass / rho) times the integral of its
        normalized kernel between the ray endpoints. Weight by rho for
        mass-weighted statistics. A missing field value omits just that
        sample. A ray without valid support gives NaN, or zero for a weight
        integral. Overlapping kernels cannot supply geometric coverage,
        peak depth or ordered emission. No pixel area averaging is applied.

        Examples
        --------
        A central ray runs through the full support of a unit kernel.

        >>> import numpy as np
        >>> from pynbodyext import viz
        >>> gas = {"pos": [[0, 0, 0]], "mass": [1], "rho": [1], "smooth": [1]}
        >>> cam = viz.Camera((0, 0, 0), (0, 0, 1), 1, 4, 1)
        >>> image = viz.scene(gas).sph().project(cam)
        >>> np.testing.assert_allclose(image.data, 1.5 / np.pi)
        """
        return Scene(_SPHVolume(self.source, fields, smooth))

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
        if not isinstance(source, (VolumeData, VolumePlan, VoronoiMeasurement, VoronoiVolume, LeafVolume, _SPHVolume)):
            raise TypeError("Projection requires a Cartesian volume, leaf grid, SPH or Voronoi source.")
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
        if isinstance(self._backend, (LeafVolume, _SPHVolume)):
            return self._backend.observe(request, batch_size=size)
        if not isinstance(self._backend, (VolumeData, VoronoiVolume, JointScene)):
            raise TypeError("An observation requires a volume or volume recipe.")
        return request.apply(self._backend, batch_size=size)


def scene(source: Any, *, key: Any = None, **options: Any) -> Scene:
    """Normalize an array, measured result, calculator or particle selection into a scene.

    Parameters
    ----------
    source : object
        Array, bin, measured field, volume, observation, calculator or particle
        view.
    key : str, optional
        Bin query or output name. Required for unselected bins.
    **options : keyword arguments
        For new arrays, declare axes, edges in dimension order, units and a mask.

    Returns
    -------
    Scene
        Adapter retaining the selected measurement or deferred calculator.

    See Also
    --------
    Scene : Access the selected source and its operations.

    Notes
    -----
    Select a Bin2D or Bin3D column with key=. A plain 3-D array requires
    physical edges. Inputs that already carry geometry retain their own axes.
    A mapping with pos (N, 3), mass and rho and no grid options supplies
    particle columns for Scene.sph.

    A measured source evaluates immediately. A compatible recipe yields another
    calculator. Recreate a scene after modifying its mesh because the first view
    can cache a spatial index.

    Examples
    --------
    Project a uniform scalar through two 1 kpc cells along +z.

    >>> from pynbodyext import viz
    >>> import numpy as np
    >>> v = viz.scene(np.ones((1, 1, 2)), edges=([0, 1], [0, 1], [0, 1, 2]))
    >>> c = viz.Camera((0.5, 0.5, 1), (0, 0, 1), 1, 2, 1)
    >>> m = v.observe(viz.view(c).integral("values", name="I"))
    >>> assert m.image("I").data[0, 0] == 2

    Integrate a single SPH kernel through its full support along a camera ray.

    >>> gas = {"pos": [[0, 0, 0]], "mass": [1], "rho": [1], "smooth": [1]}
    >>> camera = viz.Camera((0, 0, 0), (0, 0, 1), 1, 4, 1)
    >>> image = viz.scene(gas).sph().project(camera)
    >>> np.testing.assert_allclose(image.data, 1.5 / np.pi)

    Discovery
    ---------
    {"family":"measure/projection/sightlines","goal":"sph_camera","source":"gas",
     "title":"Measure a finite SPH camera projection of gas particles",
     "requires":["pos","mass","rho","smooth","camera"],
     "checks":{"frame":"Unwrap periodic seams and use one physical frame for particles and camera.",
               "kernel":"Use positive smoothing lengths h with cubic spline support 2h."},
     "scope":"Use viz.scene(gas).sph().project(camera) for one map or observe(view) for several. Rays integrate clipped kernels without pixel area averaging or ordered emission."}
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
    particle_mapping = (
        isinstance(source, Mapping)
        and not options
        and {"pos", "mass", "rho"} <= source.keys()
        and np.ndim(source["pos"]) == 2
    )
    if particle_mapping or isinstance(
        source,
        (
            SimSnap,
            VoronoiData,
            VoronoiVolume,
            LeafVolume,
            _SPHVolume,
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
    """Prepare reusable interpolation geometry on a measured Voronoi mesh.

    Parameters
    ----------
    source : VoronoiData, VoronoiVolume or Scene
        Measured generator positions and fields in a common physical frame.
    method : str
        Choose 'natural_neighbor' for Sibson weights or 'dtfe' for tetrahedral
        interpolation.
    bounds : array_like, optional
        Optional lower and upper xyz corners in kpc for finite natural
        neighbours. Omit with DTFE or prepared geometry.
    workers : int, default 1
        Positive construction worker count. Only periodic DTFE permits more than
        one.

    Returns
    -------
    MeshIndex
        Reusable interpolation geometry with site volumes in kpc³.

    See Also
    --------
    interpolate : Bind scalar or mass columns to the resulting geometry.

    Notes
    -----
    For DTFE each site gets one quarter of the volume of all incident tetrahedra.
    Natural neighbours use Voronoi cell volumes. Rebuild after moving sites or
    changing the periodic box. Extra workers increase peak memory.

    Examples
    --------
    Use a nondegenerate periodic Voronoi mesh named mesh filling a cube 2 kpc on a
    side.

    >>> from pynbodyext import viz
    >>> import numpy as np
    >>> geom = viz.prepare_mesh(mesh, method="dtfe")
    >>> assert np.isclose(geom.site_volumes.sum(), 8)
    """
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

    Parameters
    ----------
    source : measured mesh or MeshIndex
        Measured Voronoi source or precomputed geometry.
    method : str | None, optional
        Choose 'natural_neighbor' or 'dtfe'. Omit with prepared geometry.
    field : str | None, optional
        One scalar column, defaulting to rho when no columns are specified.
    mass : str | None, optional
        Single site mass column to convert to density instead of a scalar.
    fields : str, sequence or mapping, optional
        Joint scalar selections by source name or output-to-source mapping.
    masses : str, sequence or mapping, optional
        Joint mass selections as names or output-to-source mappings.
    bounds : array_like, optional
        Optional lower and upper xyz corners in kpc for finite natural
        neighbours. Omit with DTFE or prepared geometry.

    Returns
    -------
    MeshInterpolator or MeshFields
        Point sampler retaining scalar units or returning densities in Msol/kpc³.
        Multiple output names give a mapping on sampling.

    See Also
    --------
    prepare_mesh : Share geometry across independent bindings.

    Notes
    -----
    Use field or mass for a single sampler. For joint sampling pass fields
    and/or masses as names, sequences or mappings from output to source.
    The returned MeshFields supports sample(points) and selection by name.

    For site mass m and site volume V, interpolate m/V. DTFE uses linear
    barycentric interpolation in tetrahedra. Natural-neighbour weights use Voronoi
    overlap volumes. A point sample does not enforce total mass conservation on a
    grid.

    Examples
    --------
    Use a measured periodic Voronoi mesh named mesh with a uniform 40 K temp field.

    >>> from pynbodyext import viz
    >>> import numpy as np
    >>> m = viz.interpolate(mesh, method="dtfe", field="temp")
    >>> assert np.isclose(m.sample([0.5, 0.6, 0.7]), 40)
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

    Parameters
    ----------
    source : mesh, sampler or calculator
        Voronoi measurement, geometry, bound field sampler or replayable source.
    method : str | None, optional
        Choose 'natural_neighbor' or 'dtfe'. Omit with prepared geometry.
    field : str | None, optional
        One scalar column, defaulting to rho when no columns are specified.
    mass : str | None, optional
        Single site mass column to convert to density instead of a scalar.
    fields : str, sequence or mapping, optional
        Joint scalar selections by source name or output-to-source mapping.
    masses : str, sequence or mapping, optional
        Joint mass selections as names or output-to-source mappings.
    bounds : array_like, optional
        Optional lower and upper xyz corners in kpc for finite natural
        neighbours. Omit with DTFE or prepared geometry.
    resolution : int or sequence, optional
        Positive number of cells per side or three counts in xyz order.
    edges : sequence, optional
        Three increasing vectors of physical edges in kpc instead of resolution.
    name : str, default 'values'
        Output key for a single column. Use mappings for multiple channels.
    conservative : bool | None, optional
        Conserve per-site masses over the complete domain by default. Choose
        False to sample densities at centres on a subvolume.
    batch_size : int | None, optional
        Positive query block size for measured volumes. Omit with recipes.

    Returns
    -------
    VolumeData or VolumePlan
        Cartesian fields in xyz order, with scalar units preserved and mass
        converted to density in Msol/kpc³. A calculator source yields a deferred
        plan.

    See Also
    --------
    write_grid : Stream the target in xyz blocks.

    Notes
    -----
    Each selected mass is conservative by default and requires the entire
    domain. All scalar fields are sampled at centers. Use write_grid to
    stream the target to disk instead of materializing it in memory.

    Choose joint fields and masses together, or one field or mass. Conservative
    deposition normalizes contributions per source using target cell volumes.
    Verify the volume integral of density before interpreting a column map.

    Examples
    --------
    Use a periodic 2 kpc cube mesh containing 36 Msol in the mass column. Four
    cells per axis give a cell volume of 0.125 kpc³.

    >>> from pynbodyext import viz
    >>> import numpy as np
    >>> v = viz.resample(mesh, method="dtfe", mass="mass", resolution=4, name="rho")
    >>> assert np.isclose(np.sum(v["rho"]) * 0.125, 36)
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

    Parameters
    ----------
    timeline : CameraTimeline
        Scheduled poses and source loaders in increasing physical time (Gyr).
    request : View
        Projection and optional transfer settings with their camera.
    batch_size : int, default 4096
        Maximum rays or query points per batch. Use a positive integer.

    Yields
    ------
    tuple of CameraSample and Observation
        Exact time sample and measured maps in [y, x] order, one pair per
        scheduled snapshot match.

    See Also
    --------
    GalaxyTrack : Schedule poses from measured object centres.

    Notes
    -----
    The returned pairs retain physical time and snapshot indices. Display
    blends are skipped. Use timeline.render for the complete display stream.
    Loaders must supply measured scenes in a common coordinate system.

    The camera of each sample replaces the template pose. Interpolated display
    frames carry no new physical measurement.

    Examples
    --------
    Use a measured volume and a matching View named request. Schedule a midpoint
    between two snapshots.

    >>> from pynbodyext import viz
    >>> seq = viz.VolumeSequence.from_times([0.0, 1.0], [volume, volume])
    >>> timeline = seq.timeline(request.camera, times=[0.0, 0.5, 1.0])
    >>> pairs = list(viz.observe_timeline(timeline, request))
    >>> assert len(pairs) == 2 and all(t.is_snapshot for t, obs in pairs)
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
