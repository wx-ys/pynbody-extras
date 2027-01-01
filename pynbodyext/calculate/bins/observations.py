"""Bind one physical camera to named scalar projections and optional linear RGB."""

from __future__ import annotations

from collections.abc import Sequence  # noqa: TC003 - public annotations
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, ClassVar, Self, cast

import numpy as np

from pynbodyext.calculate.nodes.base import CalculatorBase  # noqa: TC001 - public annotations
from pynbodyext.calculate.nodes.post import BoundPost, Post
from pynbodyext.calculate.store.measurements import Measurement
from pynbodyext.util._integers import is_integer
from pynbodyext.util.camera import Camera
from pynbodyext.util.rays import UNWEIGHTED_PROJECTIONS, WEIGHTED_PROJECTIONS, projection_fields, projection_statistic

from .images import ImagePlan, image_type  # noqa: F401 - resolve deferred annotations
from .statistics import PIPELINE_PARSER, Percentile
from .volumes import VolumeData
from .voronoi import VoronoiData, _volume_backend

__catalog_system__ = "observation"

if TYPE_CHECKING:
    from pynbodyext.imaging.image import ImageData
    from pynbodyext.imaging.volume import JointScene, MultibandImage, RenderResult, TransferFunction, VoronoiVolume
else:
    from typing import ForwardRef

    ImageData = ForwardRef("image_type()")
    JointScene = ForwardRef("_volume_backend().JointScene")
    MultibandImage = ForwardRef("_volume_backend().MultibandImage")
    RenderResult = ForwardRef("_volume_backend().RenderResult")
    TransferFunction = ForwardRef("_volume_backend().TransferFunction")
    VoronoiVolume = ForwardRef("_volume_backend().VoronoiVolume")

# Preserve tuple order even though the portable dictionary codec sorts keys.
_Projection = tuple[str, str, str, str | None]
_Vector = tuple[str, tuple[str, str, str]]
_AXES = ("los", "horizontal", "vertical")
_RGB = ("R", "G", "B")


def _name(value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Supply a nonempty field or output name.")
    return value


def _vectors(items: Sequence[_Vector]) -> tuple[_Vector, ...]:
    """Validate and detach versioned declarations, including JSON lists."""
    if not isinstance(items, (tuple, list)):
        raise ValueError("Supply a sequence of vector declarations.")
    names: set[str] = set()
    result: list[_Vector] = []
    for item in items:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError("Supply a vector name and three components.")
        name, components = item
        if not _name(name).isidentifier() or name in names:
            raise ValueError("Vector names must be distinct identifiers.")
        names.add(name)
        if not isinstance(components, (list, tuple)) or len(components) != 3:
            raise ValueError("Supply the three Cartesian component names in xyz order.")
        x, y, z = map(_name, components)
        if len({x, y, z}) != 3:
            raise ValueError("Supply three distinct component names.")
        result.append((name, (x, y, z)))
    return tuple(result)


class Observation(Measurement):
    """Collect scientific projections and optional linear render bands from one camera.

    Use image(name) to read a detached scientific map. Request
    View.coverage(field) for a particular column's finite path fraction.
    The separate coverage and transmittance attributes describe the render.

    Attributes
    ----------
    images : dict of ImageData
        Scientific maps by output name, each in (ny, nx) image order with
        the units appropriate to its statistic.
    projections : tuple
        Output name, statistic, field and optional weight for each map.
    geometry : str
        Source geometry, for example cartesian or voronoi.
    camera : dict
        Serialized detector geometry used for all images.
    transfer : dict or None
        Serialized transfer function if a render was requested.
    bands : MultibandImage or None
        Named linear render channels in RGB order, before display stretching.
    coverage : ndarray or None
        Fraction of the ray with valid render support per pixel.
    transmittance : ndarray or None
        Surviving fraction of background light for the optional render.

    See Also
    --------
    View : Choose the projections, camera and optional render.
    ObservationPlan : Bind these measurements to a volume calculator.

    Notes
    -----
    A density integral sums density times physical path length in each
    traversed cell. Attenuation changes rendered light independently of
    this map. Without a render, band(name) and to_frame() raise ValueError.

    Examples
    --------
    >>> import numpy as np
    >>> from pynbodyext.calculate import VolumeData, view
    >>> from pynbodyext.util.camera import Camera
    >>> grid = VolumeData.from_arrays(np.full((2, 1, 1), 3.0), units="Msol kpc^-3", edges=([0, 1, 2], [0, 1], [0, 2]))
    >>> camera = Camera([1, 0.5, 1], [0, 0, 1], [2, 1], 2, [2, 1])
    >>> observed = view(camera).integral(name="column").apply(grid)
    >>> column = observed.image("column")
    >>> assert column.data.shape == (1, 2) and np.allclose(column.data, 6.0)
    >>> assert np.isclose(column.units.ratio("Msol kpc^-2"), 1.0) and observed.bands is None
    """

    _visual_product = "observation"

    images: dict[str, ImageData]
    projections: tuple[_Projection, ...]
    geometry: str
    camera: dict[str, Any]
    transfer: dict[str, Any] | None
    bands: MultibandImage | None
    coverage: np.ndarray | None
    transmittance: np.ndarray | None

    @property
    def vectors(self) -> tuple[_Vector, ...]:
        """Return the input declarations, or an empty tuple when none were specified."""
        return self.get("vectors", ())

    def image(self, name: str) -> ImageData:
        """Select one named scientific map in image order."""
        return self.images[name]

    def band(self, name: str) -> ImageData:
        """Select one linear render channel before display stretching."""
        if self.bands is None:
            raise ValueError("No rendered bands were requested.")
        return self.bands[name]

    def to_frame(self) -> RenderResult:
        """Reassemble the linear render in its original RGB order."""
        if self.bands is None or self.transmittance is None or self.coverage is None:
            raise ValueError("No render was requested.")
        rgb = np.stack([band.data for band in self.bands.values()], axis=-1)
        return _volume_backend().RenderResult(Camera.from_dict(self.camera), rgb, self.transmittance, self.coverage)


class ObservationPlan(BoundPost[Observation]):
    """Bind several named camera projections to a volume-producing calculator.

    Parameters
    ----------
    operation : str
        Registered operation identifier, supplied by the binding operation.
    version : int
        Operation revision required when reconstructing the recipe.
    _config : dict
        Serialized operation settings. Use the public binding syntax below.
    source : calculator
        A calculator producing a supported volume in the camera frame.

    Returns
    -------
    Observation
        .run(sim).value contains named scientific images, camera geometry and the
        projection settings.

    See Also
    --------
    view : Configure the detector and select the required statistics.

    Notes
    -----
    Bind a configured View to its source. The measurements share the same
    sightlines. Selecting image(name) on the plan creates a new image calculator.
    A request with a transfer function also provides rendered bands.

    Examples
    --------
    Use a stellar snapshot sim at x = [0.25, 0.75, 1.5] kpc with y = z = 0.5 kpc
    and masses [1, 3, 5] Msol.

    >>> import numpy as np
    >>> from pynbodyext.calculate.bins.observations import ObservationPlan, view
    >>> from pynbodyext.calculate import Bin1D
    >>> x = Bin1D("x", edges=[0, 1, 2])
    >>> y = Bin1D("y", edges=[0, 1])
    >>> z = Bin1D("z", edges=[0, 1])
    >>> volume = (x @ y @ z)["mass.sum.density"].volume
    >>> from pynbodyext import viz
    >>> camera = viz.Camera([1, 0.5, 0.5], [0, 0, 1], [2, 1], 1, [2, 1])
    >>> obs = view(camera).integral(name="column")(volume)
    >>> assert isinstance(obs, ObservationPlan)
    >>> np.testing.assert_allclose(obs.image("column")(sim).data, [[4, 5]])
    """

    signature_name = "pynbodyext.calculate.ObservationPlan"
    signature_version = 1
    # Serialized View records bind fields by name, including nested camera settings.
    _nested_keyword_settings = True

    def image(self, name: str) -> ImagePlan:
        """Select a requested scientific image."""
        if _name(name) not in (item[0] for item in self.settings["request"]["projections"]):
            raise KeyError(name)
        return cast("ImagePlan", _SelectOutput(name)(self))

    def band(self, name: str) -> ImagePlan:
        """Select a linear band by its configured name."""
        request = self.settings["request"]
        if request["transfer"] is None:
            raise ValueError("No rendered bands were requested.")
        if _name(name) not in request["bands"]:
            raise KeyError(name)
        return cast("ImagePlan", _SelectOutput(name, True)(self))


class RenderPlan(ObservationPlan):
    """Evaluate a shared observation with an additional linear colour render.

    Parameters
    ----------
    operation : str
        Registered operation identifier, supplied by the binding operation.
    version : int
        Operation revision required when reconstructing the recipe.
    _config : dict
        Serialized operation settings. Use the public binding syntax below.
    source : calculator
        Volume-producing calculator for the configured camera.

    Returns
    -------
    Observation
        .run(sim).value includes linear bands, render coverage and transmittance
        alongside any named scientific images.

    See Also
    --------
    ObservationPlan : Request scalar maps on the same camera without a render.

    Notes
    -----
    Call render on the View before binding it to the volume. The transfer function
    specifies the emission and any absorption. Use band(name) for one linear
    channel, and image(name) for a scalar projection. Coverage of a render and
    finite support for a particular grid field can differ.

    Examples
    --------
    Use a stellar snapshot sim at x = [0.25, 0.75, 1.5] kpc with y = z = 0.5 kpc
    and masses [1, 3, 5] Msol.

    >>> import numpy as np
    >>> from pynbodyext.calculate.bins.observations import RenderPlan, view
    >>> from pynbodyext.calculate import Bin1D
    >>> x = Bin1D("x", edges=[0, 1, 2])
    >>> y = Bin1D("y", edges=[0, 1])
    >>> z = Bin1D("z", edges=[0, 1])
    >>> volume = (x @ y @ z)["mass.sum.density"].volume
    >>> from pynbodyext import viz
    >>> camera = viz.Camera([1, 0.5, 0.5], [0, 0, 1], [2, 1], 1, [2, 1])
    >>> tf = viz.TransferFunction().constant(color="red")
    >>> obs = view(camera).render(tf, bands=("R", "G", "B"))(volume)
    >>> assert isinstance(obs, RenderPlan)
    >>> assert np.all(obs.band("R")(sim).data > 0)
    >>> np.testing.assert_allclose(obs.band("G")(sim).data, 0)
    """

    signature_name = "pynbodyext.calculate.RenderPlan"
    signature_version = 1


@dataclass(frozen=True)
class _SelectOutput(Post[Observation, "ImageData"], name="observation_image"):
    """Select a named scalar image or linear band from a measured observation.

    Parameters
    ----------
    key : str
        Name of the requested projection or rendered band.
    band : bool, default False
        Select a linear render channel when True.

    Returns
    -------
    ImageData
        The selected detector image in row y, column x order.

    Notes
    -----
    Select a scientific output before applying a display stretch. Use
    observation.image(name) for a scalar projection or observation.band(name)
    for a rendered linear band. Both use the observation's original camera.

    Examples
    --------
    >>> from pynbodyext.calculate import Bin1D
    >>> from pynbodyext import viz
    >>> x, y, z = (Bin1D(k, edges=[0, 1, 2]) for k in "xyz")
    >>> volume = (x @ y @ z)["mass.sum.density"].volume
    >>> camera = viz.Camera([1, 1, 1], [0, 0, 1], 2, 2, (2, 2))
    >>> observation = viz.view(camera).integral(name="column")(volume)
    >>> plan = observation.image("column")
    >>> assert plan.operation == "value.observation_image"
    """

    key: str
    band: bool = False

    def __post_init__(self) -> None:
        _name(self.key)
        if not isinstance(self.band, bool):
            raise TypeError("The band selector must be a Boolean.")

    def _node_type(self) -> type[ImagePlan]:
        return ImagePlan

    def process(self, value: Observation) -> ImageData:
        return value.band(self.key) if self.band else value.image(self.key)


@dataclass(frozen=True)
class View:
    """Immutable, JSON-compatible observation request for a single camera.

    Pass a Calculator to bind this request as a Post, or apply it to a
    measured volume. Scalar maps retain the independent projection rules of
    their source and are unaffected by attenuation in the RGB render.

    Parameters
    ----------
    camera : Camera
        Detector in the same physical frame as the volume. Resolution is
        (nx, ny) and bare camera lengths are in kpc.
    projections : tuple, optional
        Requests of the form (output, statistic, field, weight). Build these
        with integral, mean, coverage or query. Output names must be unique.
    transfer : TransferFunction or None, optional
        Enable emission and attenuation along the same rays when supplied.
    bands : tuple of str, optional
        Three distinct names for the render channels, default R, G, B.
    vectors : tuple, optional
        Pairs of vector name and three physical component names in xyz order.
        The los component is positive from the near plane to the far plane.

    Returns
    -------
    View
        Each added measurement returns a new request. Calling request(source)
        binds an ObservationPlan to a calculator. Calling request.apply(data)
        on a measured volume computes an Observation immediately.

    See Also
    --------
    VolumeData : Prepare Cartesian fields in bin order.
    VoronoiData : Retain scalar values in generator order.
    Observation : Access the resulting images and settings.

    Notes
    -----
    Request at least one projection or render before evaluating. Compatible
    maps share ray segments. A weighted mean of f uses the sum of f w Δℓ
    divided by the sum of w Δℓ, where w is a physical weight column and Δℓ
    the sampled path length. The source_fields property lists the required
    inputs. The serialized request contains no volume samples.

    Examples
    --------
    >>> from pynbodyext.calculate import View, VolumeData
    >>> from pynbodyext.util.camera import Camera
    >>> camera = Camera([0.5, 0.5, 1], [0, 0, 1], 1, 2, 1)
    >>> request = View(camera).mean("temp", weight="rho", name="T")
    >>> grid = VolumeData.from_arrays(
    ...     {"rho": [[[1.0, 3.0]]], "temp": [[[10.0, 30.0]]]},
    ...     edges=([0, 1], [0, 1], [0, 1, 2]),
    ...     units={"rho": "Msol kpc^-3", "temp": "K"},
    ... )
    >>> restored = View.from_dict(request.to_dict())
    >>> assert restored.apply(grid).image("T").data[0, 0] == 25
    """

    _viz_kind: ClassVar[str] = "view_v1"
    camera: Camera
    projections: tuple[_Projection, ...] = ()
    transfer: TransferFunction | None = None
    bands: tuple[str, ...] = _RGB
    vectors: tuple[_Vector, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.camera, Camera):
            raise TypeError("Supply a Camera for the view.")
        if self.transfer is not None and not isinstance(self.transfer, _volume_backend().TransferFunction):
            raise TypeError("Supply a TransferFunction for rendering.")
        if (
            not isinstance(self.bands, (list, tuple))
            or len(self.bands) != 3
            or len({_name(b) for b in self.bands}) != 3
        ):
            raise ValueError("Supply three distinct band names in RGB order.")
        object.__setattr__(self, "bands", tuple(self.bands))
        object.__setattr__(self, "vectors", _vectors(self.vectors))
        virtual = {f"{name}.{axis}" for name, _ in self.vectors for axis in _AXES}
        if any(virtual.intersection(xyz) for _, xyz in self.vectors):
            raise ValueError("Vector components must refer to physical input columns.")
        if virtual and self.transfer is not None and virtual.intersection(self.transfer.fields):
            raise ValueError("Use physical input columns for transfer functions.")
        outputs: set[str] = set()
        validated: list[_Projection] = []
        for item in self.projections:
            if not isinstance(item, (list, tuple)) or len(item) != 4:
                raise ValueError("Each projection requires an output, statistic, field and optional weight.")
            output, statistic, field, weight = item
            if _name(output) in outputs:
                raise ValueError("Supply distinct projection names.")
            if statistic not in (*WEIGHTED_PROJECTIONS, *UNWEIGHTED_PROJECTIONS):
                if (
                    not isinstance(statistic, str)
                    or not statistic.startswith("p")
                    or Percentile.valid(statistic) is None
                ):
                    raise ValueError(f"Unknown projection statistic {statistic!r}.")
            if weight is not None and statistic in UNWEIGHTED_PROJECTIONS:
                raise ValueError(f"{statistic} does not accept a weight.")
            if weight is not None and _name(weight) in virtual:
                raise ValueError("Use a physical input column as the weight.")
            outputs.add(output)
            validated.append((output, statistic, _name(field), _name(weight) if weight is not None else None))
        object.__setattr__(self, "projections", tuple(validated))

    def subview(self, roi: Any, *, resolution: int | tuple[int, int]) -> Self:
        """Keep all measurements and resample a parent detector rectangle.

        Pass (xmin, xmax, ymin, ymax) in kpc or compatible lengths and an
        output resolution in (x, y) order. Call scene.observe with the returned
        request to measure the detail. Only orthographic cameras support this.
        """
        return replace(self, camera=self.camera.subview(roi, resolution=resolution))

    def vector(self, name: str, *, components: Sequence[str]) -> Self:
        """Declare three Cartesian fields for name.los, name.horizontal and name.vertical.

        Each sample must have all three components. Results use the first
        component's units. Positive LOS points from the near to the far plane.
        """
        if isinstance(components, str) or len(components) != 3:
            raise ValueError("Supply three component names in xyz order.")
        x, y, z = components
        return replace(self, vectors=(*self.vectors, (name, (x, y, z))))

    @property
    def _vector_fields(self) -> dict[str, tuple[str, str, str]]:
        requested = {field for _, _, field, _ in self.projections}
        return {key: xyz for name, xyz in self.vectors for axis in _AXES if (key := f"{name}.{axis}") in requested}

    @property
    def source_fields(self) -> tuple[str, ...]:
        """Physical columns used for the maps and optional render, in first-use order."""
        return projection_fields(self.projections, self._vector_fields, self.transfer.fields if self.transfer else ())

    def _add(self, statistic: str, field: str, name: str | None, weight: str | None = None) -> Self:
        if name is None:
            name = field if statistic == "integral" else f"{field}_{statistic}"
        item = (name, statistic, field, weight)
        return replace(self, projections=(*self.projections, item))

    def query(self, *keys: str) -> Self:
        """Append named field.statistic[@weight] maps with positive path weights.

        Percentiles invert the cumulative path measure. Use explicit fields for
        transforms and integral for column integrals. Keys remain output names.
        """
        if not keys:
            raise ValueError("Supply at least one projection query.")
        items = []
        for key in keys:
            parsed = PIPELINE_PARSER.split(_name(key))
            if parsed is None:
                raise ValueError(f"Expected field.statistic[@weight], got {key!r}.")
            field, transforms, token, weight = parsed
            if transforms:
                if len(transforms) != 1 or transforms[0] not in _AXES or field not in dict(self.vectors):
                    raise ValueError(
                        f"Projection queries require an explicit scalar field or vector component, got {key!r}."
                    )
                field = f"{field}.{transforms[0]}"
            mode = projection_statistic(token, weight)
            items.append((key, mode, field, weight))
        return replace(self, projections=(*self.projections, *items))

    def percentile(self, field: str, percentile: float, *, weight: str | None = None, name: str | None = None) -> Self:
        """Invert the cumulative weighted path at a percentage from 0 through 100.

        Notes
        -----
        For finite field values f along each ray, use positive weights u = w dl, where dl is
        the segment length and w defaults to one. Sort f in ascending order and return the
        first value reaching p/100 of the total weight. The endpoints give the minimum and
        maximum in field units.

        Examples
        --------
        Use a one-pixel ``camera`` pointing along +z through two successive 1 kpc cells of a
        VolumeData ``grid`` with temp = [10, 30] K and rho = [1, 3] Msol kpc^-3.

        >>> import numpy as np
        >>> from pynbodyext.calculate import View
        >>> request = View(camera).percentile("temp", 25, weight="rho", name="map")
        >>> image = request.apply(grid).image("map")
        >>> np.testing.assert_allclose(image.data, [[10]])
        """
        if (
            isinstance(percentile, (bool, np.timedelta64))
            or not isinstance(percentile, (int, float, np.integer, np.floating))
            or not 0 <= percentile <= 100
        ):
            raise ValueError("Expected a finite percentile in [0, 100].")
        token = np.format_float_positional(float(percentile) or 0.0, trim="-")
        return self._add(f"p{token}", field, name, weight)

    def median(self, field: str = "values", *, weight: str | None = None, name: str | None = None) -> Self:
        """Return the lowest field value reaching half the positive path weight.

        Notes
        -----
        For finite field values f along each ray, use positive weights u = w dl, where dl is
        the segment length and w defaults to one. The median is the first sorted f with
        cumulative weight at least half the total. Two equally weighted values give the
        smaller one in field units.

        Examples
        --------
        Use a one-pixel ``camera`` pointing along +z through two successive 1 kpc cells of a
        VolumeData ``grid`` with temp = [10, 30] K and rho = [1, 3] Msol kpc^-3.

        >>> import numpy as np
        >>> from pynbodyext.calculate import View
        >>> request = View(camera).median("temp", weight="rho", name="map")
        >>> image = request.apply(grid).image("map")
        >>> np.testing.assert_allclose(image.data, [[30]])
        """
        return self.percentile(field, 50, weight=weight, name=f"{field}_median" if name is None else name)

    def rms(self, field: str = "values", *, weight: str | None = None, name: str | None = None) -> Self:
        """Add the root mean square in field units.

        Notes
        -----
        For finite field values f along each ray, use positive weights u = w dl, where dl is
        the segment length and w defaults to one. Compute sqrt(sum(u f^2) / sum(u)) in field
        units. This includes any nonzero mean.

        Examples
        --------
        Use a one-pixel ``camera`` pointing along +z through two successive 1 kpc cells of a
        VolumeData ``grid`` with temp = [10, 30] K and rho = [1, 3] Msol kpc^-3.

        >>> import numpy as np
        >>> from pynbodyext.calculate import View
        >>> request = View(camera).rms("temp", weight="rho", name="map")
        >>> image = request.apply(grid).image("map")
        >>> np.testing.assert_allclose(image.data, [[np.sqrt(700)]])
        """
        return self._add("rms", field, name, weight)

    def skewness(self, field: str = "values", *, weight: str | None = None, name: str | None = None) -> Self:
        """Add the dimensionless third standardized population moment.

        Notes
        -----
        For finite field values f along each ray, use positive weights u = w dl, where dl is
        the segment length and w defaults to one. With weighted population mean m and standard
        deviation s, return sum(u (f - m)^3) / (sum(u) s^3). A constant field has undefined
        skewness.

        Examples
        --------
        Use a one-pixel ``camera`` pointing along +z through two successive 1 kpc cells of a
        VolumeData ``grid`` with temp = [10, 30] K and rho = [1, 3] Msol kpc^-3.

        >>> import numpy as np
        >>> from pynbodyext.calculate import View
        >>> request = View(camera).skewness("temp", weight="rho", name="map")
        >>> image = request.apply(grid).image("map")
        >>> np.testing.assert_allclose(image.data, [[-2 / np.sqrt(3)]])
        >>> np.testing.assert_allclose(image.units.ratio("1"), 1)
        """
        return self._add("skewness", field, name, weight)

    def integral(self, field: str = "values", *, name: str | None = None) -> Self:
        """Add a path integral named after its field by default.

        Notes
        -----
        Each pixel sums f dl over finite cells with ray segment length dl. Multiplying a
        volume density by the traversed length gives a surface density in mass per area.

        Examples
        --------
        Use a one-pixel ``camera`` pointing along +z through two successive 1 kpc cells of a
        VolumeData ``grid`` with temp = [10, 30] K and rho = [1, 3] Msol kpc^-3.

        >>> import numpy as np
        >>> from pynbodyext.calculate import View
        >>> request = View(camera).integral("rho", name="map")
        >>> image = request.apply(grid).image("map")
        >>> np.testing.assert_allclose(image.data, [[4]])
        >>> np.testing.assert_allclose(image.units.ratio("Msol kpc^-2"), 1)
        """
        return self._add("integral", field, name)

    def mean(self, field: str = "values", *, weight: str | None = None, name: str | None = None) -> Self:
        """Add a path mean, optionally weighted by a second field.

        Notes
        -----
        For finite field values f along each ray, use positive weights u = w dl, where dl is
        the segment length and w defaults to one. Compute sum(u f) / sum(u) in field units.
        Weighting temperature by density gives a column mass weighted temperature.

        Examples
        --------
        Use a one-pixel ``camera`` pointing along +z through two successive 1 kpc cells of a
        VolumeData ``grid`` with temp = [10, 30] K and rho = [1, 3] Msol kpc^-3.

        >>> import numpy as np
        >>> from pynbodyext.calculate import View
        >>> request = View(camera).mean("temp", weight="rho", name="map")
        >>> image = request.apply(grid).image("map")
        >>> np.testing.assert_allclose(image.data, [[25]])
        >>> np.testing.assert_allclose(image.units.ratio("K"), 1)
        """
        return self._add("mean", field, name, weight)

    def variance(self, field: str = "values", *, weight: str | None = None, name: str | None = None) -> Self:
        """Add the population variance with the same path weights as the mean.

        Notes
        -----
        For finite field values f along each ray, use positive weights u = w dl, where dl is
        the segment length and w defaults to one. With m = sum(u f) / sum(u), compute sum(u (f
        - m)^2) / sum(u) in squared field units. This population moment has no sample
        correction.

        Examples
        --------
        Use a one-pixel ``camera`` pointing along +z through two successive 1 kpc cells of a
        VolumeData ``grid`` with temp = [10, 30] K and rho = [1, 3] Msol kpc^-3.

        >>> import numpy as np
        >>> from pynbodyext.calculate import View
        >>> request = View(camera).variance("temp", weight="rho", name="map")
        >>> image = request.apply(grid).image("map")
        >>> np.testing.assert_allclose(image.data, [[75]])
        >>> np.testing.assert_allclose(image.units.ratio("K^2"), 1)
        """
        return self._add("variance", field, name, weight)

    def std(self, field: str = "values", *, weight: str | None = None, name: str | None = None) -> Self:
        """Add the population standard deviation in the original field units.

        Notes
        -----
        For finite field values f along each ray, use positive weights u = w dl, where dl is
        the segment length and w defaults to one. For weighted mean m the dispersion is
        sqrt(sum(u (f - m)^2) / sum(u)), in field units. A nonzero constant field gives zero
        dispersion.

        Examples
        --------
        Use a one-pixel ``camera`` pointing along +z through two successive 1 kpc cells of a
        VolumeData ``grid`` with temp = [10, 30] K and rho = [1, 3] Msol kpc^-3.

        >>> import numpy as np
        >>> from pynbodyext.calculate import View
        >>> request = View(camera).std("temp", weight="rho", name="map")
        >>> image = request.apply(grid).image("map")
        >>> np.testing.assert_allclose(image.data, [[np.sqrt(75)]])
        """
        return self._add("std", field, name, weight)

    def weight_integral(self, field: str = "values", *, weight: str | None = None, name: str | None = None) -> Self:
        """Integrate the positive weight over finite field samples, or their length without a weight.

        Notes
        -----
        For finite field values f along each ray, use positive weights u = w dl, where dl is
        the segment length and w defaults to one. The map gives sum(u), the denominator of the
        weighted mean. For a density weight this is the surface density of cells supporting
        the measurement.

        Examples
        --------
        Use a one-pixel ``camera`` pointing along +z through two successive 1 kpc cells of a
        VolumeData ``grid`` with temp = [10, 30] K and rho = [1, 3] Msol kpc^-3.

        >>> import numpy as np
        >>> from pynbodyext.calculate import View
        >>> request = View(camera).weight_integral("temp", weight="rho", name="map")
        >>> image = request.apply(grid).image("map")
        >>> np.testing.assert_allclose(image.data, [[4]])
        >>> np.testing.assert_allclose(image.units.ratio("Msol kpc^-2"), 1)
        """
        return self._add("weight_integral", field, name, weight)

    def minimum(self, field: str = "values", *, name: str | None = None) -> Self:
        """Add the lowest finite cell value along each ray.

        Notes
        -----
        For each pixel take min(f) over finite values in intersected cells. The result retains
        field units and even a short crossing can set the minimum.

        Examples
        --------
        Use a one-pixel ``camera`` pointing along +z through two successive 1 kpc cells of a
        VolumeData ``grid`` with temp = [10, 30] K and rho = [1, 3] Msol kpc^-3.

        >>> import numpy as np
        >>> from pynbodyext.calculate import View
        >>> request = View(camera).minimum("temp", name="map")
        >>> image = request.apply(grid).image("map")
        >>> np.testing.assert_allclose(image.data, [[10]])
        """
        return self._add("minimum", field, name)

    def maximum(self, field: str = "values", *, name: str | None = None) -> Self:
        """Add the highest finite cell value along each ray.

        Notes
        -----
        For each pixel take max(f) over finite values in intersected cells. The result retains
        field units and even a short crossing can set the maximum.

        Examples
        --------
        Use a one-pixel ``camera`` pointing along +z through two successive 1 kpc cells of a
        VolumeData ``grid`` with temp = [10, 30] K and rho = [1, 3] Msol kpc^-3.

        >>> import numpy as np
        >>> from pynbodyext.calculate import View
        >>> request = View(camera).maximum("temp", name="map")
        >>> image = request.apply(grid).image("map")
        >>> np.testing.assert_allclose(image.data, [[30]])
        """
        return self._add("maximum", field, name)

    def peak_depth(self, field: str = "values", *, name: str | None = None) -> Self:
        """Locate the first maximum in kpc from the near plane, using the midpoint of a flat peak.

        Notes
        -----
        Traverse each ray from the near plane and retain the depth of its first maximum. For a
        constant cell segment spanning depths a and b, use (a + b) / 2 in kpc.

        Examples
        --------
        Use a one-pixel ``camera`` pointing along +z through two successive 1 kpc cells of a
        VolumeData ``grid`` with temp = [10, 30] K and rho = [1, 3] Msol kpc^-3.

        >>> import numpy as np
        >>> from pynbodyext.calculate import View
        >>> request = View(camera).peak_depth("temp", name="map")
        >>> image = request.apply(grid).image("map")
        >>> np.testing.assert_allclose(image.data, [[1.5]])
        >>> np.testing.assert_allclose(image.units.ratio("kpc"), 1)
        """
        return self._add("peak_depth", field, name)

    def coverage(self, field: str = "values", *, name: str | None = None) -> Self:
        """Add a map of the finite path fraction of the specified field.

        Notes
        -----
        Divide the total path length with finite field values by the requested ray length.
        This dimensionless fraction includes uncovered distance in its denominator.

        Examples
        --------
        Use a one-pixel ``camera`` pointing along +z through two successive 1 kpc cells of a
        VolumeData ``grid`` with temp = [10, 30] K and rho = [1, 3] Msol kpc^-3.

        >>> import numpy as np
        >>> from pynbodyext.calculate import View
        >>> request = View(camera).coverage("temp", name="map")
        >>> image = request.apply(grid).image("map")
        >>> np.testing.assert_allclose(image.data, [[1]])
        >>> np.testing.assert_allclose(image.units.ratio("1"), 1)
        """
        return self._add("coverage", field, name)

    def render(self, transfer: TransferFunction, *, bands: Sequence[str] = _RGB) -> Self:
        """Include a linear RGB render with three optionally renamed channels."""
        if self.transfer is not None:
            raise ValueError("A view can request only one render.")
        if transfer is None:
            raise TypeError("Supply a TransferFunction for rendering.")
        return replace(self, transfer=transfer, bands=tuple(bands))

    def to_dict(self) -> dict[str, Any]:
        """Return detached settings for portable replay."""
        return {
            "version": 2 if self.vectors else 1,
            **({"vectors": self.vectors} if self.vectors else {}),
            "camera": self.camera.to_dict(),
            "projections": self.projections,
            "transfer": None if self.transfer is None else self.transfer.to_dict(),
            "bands": self.bands,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Self:
        """Restore one versioned request without importing classes by name."""
        keys = {"version", "camera", "projections", "transfer", "bands"}
        if isinstance(data, dict) and type(data.get("version")) is int and data["version"] == 2:
            keys.add("vectors")
            if not isinstance(data.get("vectors"), (list, tuple)) or not data["vectors"]:
                raise ValueError("Expected vector declarations in a version 2 observation request.")
        if (
            not isinstance(data, dict)
            or data.keys() != keys
            or type(data["version"]) is not int
            or data["version"] not in (1, 2)
            or not isinstance(data["projections"], (list, tuple))
        ):
            raise ValueError("Expected a version 1 or 2 observation request.")
        transfer = None
        if data["transfer"] is not None:
            transfer = _volume_backend().TransferFunction.from_dict(data["transfer"])
        return cls(
            Camera.from_dict(data["camera"]),
            tuple(data["projections"]),
            transfer,
            data["bands"],
            data.get("vectors", ()),
        )

    def _check_outputs(self) -> None:
        if not self.projections and self.transfer is None:
            raise ValueError("Please request at least one projection or render.")

    def __call__(self, source: CalculatorBase[Any, Any]) -> ObservationPlan:
        """Bind the full request to a volume-producing Calculator."""
        self._check_outputs()
        return cast("ObservationPlan", _Observe(self.to_dict())(source))

    def apply(
        self, value: VolumeData | VoronoiData | VoronoiVolume | JointScene, *, batch_size: int = 4096
    ) -> Observation:
        """Share ray segments for all fields and optional RGB.

        Stars affect only the render.
        """
        self._check_outputs()
        if not is_integer(batch_size, 1):
            raise ValueError("batch_size must be a positive integer.")
        renderer = value.scene() if isinstance(value, VoronoiData) else value
        source = renderer.gas if isinstance(renderer, _volume_backend().JointScene) else renderer
        if not isinstance(source, (VolumeData, _volume_backend().VoronoiVolume)):
            raise TypeError("Supply a Cartesian volume, VoronoiData or a reusable VoronoiVolume.")
        if self.projections:
            from pynbodyext.imaging.volume._observation import observe

            stars = renderer.stars if isinstance(renderer, _volume_backend().JointScene) else None
            images, frame = observe(
                source,
                self.camera,
                self.projections,
                self.transfer,
                stars,
                int(batch_size),
                vectors=self._vector_fields,
            )
        else:
            images = {}
            assert self.transfer is not None
            frame = renderer.render(self.camera, self.transfer, batch_size=batch_size)
        return self._result(images, frame, geometry="cartesian" if isinstance(source, VolumeData) else "voronoi")

    def _result(self, images: dict[str, ImageData], frame: RenderResult | None, *, geometry: str) -> Observation:
        """Attach the same request metadata to live, adaptive and tiled results."""
        return Observation(
            **({"vectors": self.vectors} if self.vectors else {}),
            images=images,
            projections=self.projections,
            geometry=geometry,
            camera=self.camera.to_dict(),
            transfer=None if self.transfer is None else self.transfer.to_dict(),
            bands=None if frame is None else frame.multiband(self.bands),
            transmittance=None if frame is None else frame.transmittance,
            coverage=None if frame is None else frame.coverage,
        )


@dataclass(frozen=True)
class _Observe(Post[Any, Observation], name="observe"):
    """Apply a saved camera and output configuration to a volume to produce an observation.

    Parameters
    ----------
    request : dict
        Serialized view with a camera, named scalar projections and optional
        render configuration. Scenes and live objects stay outside the recipe.

    Returns
    -------
    Observation
        The camera and measured outputs after evaluation of the volume plan.

    Notes
    -----
    The view binds the camera and requested scalar maps or rendered bands to
    a physical volume. An integral map sums the field times each ray segment
    length. For density in Msol/kpc³ and path lengths in kpc the output has
    units of Msol/kpc².

    Examples
    --------
    >>> from pynbodyext.calculate import Bin1D
    >>> from pynbodyext import viz
    >>> x, y, z = (Bin1D(k, edges=[0, 1, 2]) for k in "xyz")
    >>> volume = (x @ y @ z)["mass.sum.density"].volume
    >>> camera = viz.Camera([1, 1, 1], [0, 0, 1], 2, 2, (2, 2))
    >>> plan = viz.view(camera).integral(name="column")(volume)
    >>> assert plan.operation == "value.observe"
    """

    request: dict[str, Any]
    _view: View = field(init=False, repr=False)

    def __post_init__(self) -> None:
        configured = View.from_dict(self.request)
        configured._check_outputs()
        object.__setattr__(self, "_view", configured)

    def _node_type(self) -> type[ObservationPlan]:
        return ObservationPlan if self._view.transfer is None else RenderPlan

    def process(self, value: Any) -> Observation:
        return self._view.apply(value)


def view(camera: Camera) -> View:
    """Start a set of scientific projections and optional rendering on a shared physical camera.

    Parameters
    ----------
    camera : Camera
        Physical detector centre, direction, extent, depth and pixel resolution.

    Returns
    -------
    View
        A request builder. Add named products, then call apply on a measured
        volume or bind a calculator to obtain an observation plan.

    See Also
    --------
    ObservationPlan : Bind configured projections to a reusable source.

    Notes
    -----
    All requested images use the same camera and finite paths. A density integral
    sums density times segment length. A mean divides a weighted line integral by
    its support. Give each requested map a distinct name.

    Examples
    --------
    Use a stellar snapshot sim at x = [0.25, 0.75, 1.5] kpc with y = z = 0.5 kpc
    and masses [1, 3, 5] Msol.

    >>> import numpy as np
    >>> from pynbodyext.calculate.bins.observations import view
    >>> from pynbodyext.calculate import Bin1D
    >>> x = Bin1D("x", edges=[0, 1, 2])
    >>> y = Bin1D("y", edges=[0, 1])
    >>> z = Bin1D("z", edges=[0, 1])
    >>> volume = (x @ y @ z)["mass.sum.density"].volume
    >>> data = volume(sim)
    >>> from pynbodyext import viz
    >>> camera = viz.Camera([1, 0.5, 0.5], [0, 0, 1], [2, 1], 1, [2, 1])
    >>> request = view(camera).integral(name="column")
    >>> out = request.apply(data)
    >>> np.testing.assert_allclose(out.image("column").data, [[4, 5]])
    """
    return View(camera)
