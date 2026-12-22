"""Bind one physical camera to named scalar projections and optional linear RGB."""

from __future__ import annotations

from collections.abc import Sequence  # noqa: TC003 - public annotations
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, ClassVar, Self, cast

import numpy as np

from pynbodyext.calculate.nodes.base import CalculatorBase  # noqa: TC001 - public annotations
from pynbodyext.calculate.nodes.post import BoundPost, Post
from pynbodyext.calculate.store.measurements import Measurement
from pynbodyext.util.camera import Camera

from .images import ImagePlan, image_type  # noqa: F401 - resolve deferred annotations
from .statistics import PIPELINE_PARSER, Percentile
from .volumes import VolumeData, _volume_plot
from .voronoi import VoronoiData

if TYPE_CHECKING:
    from pynbodyext.plot.image import ImageData
    from pynbodyext.plot.volume import JointScene, MultibandImage, RenderResult, TransferFunction, VoronoiVolume
else:
    from typing import ForwardRef

    ImageData = ForwardRef("image_type()")
    JointScene = ForwardRef("_volume_plot().JointScene")
    MultibandImage = ForwardRef("_volume_plot().MultibandImage")
    RenderResult = ForwardRef("_volume_plot().RenderResult")
    TransferFunction = ForwardRef("_volume_plot().TransferFunction")
    VoronoiVolume = ForwardRef("_volume_plot().VoronoiVolume")

# Preserve tuple order even though the portable dictionary codec sorts keys.
_Projection = tuple[str, str, str, str | None]
_RGB = ("R", "G", "B")
_WEIGHTED = ("mean", "variance", "std", "weight_integral", "rms", "skewness")
_ALIASES = {"disp": "std", "dispersion": "std", "min": "minimum", "max": "maximum", "med": "p50", "median": "p50"}
_UNWEIGHTED = ("integral", "coverage", "minimum", "maximum", "peak_depth")


def _name(value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Supply a nonempty field or output name.")
    return value


class Observation(Measurement):
    """Detached images and the settings that produced them.

    Coverage and transmittance refer to the optional linear render. Request
    coverage(field) for a particular scientific column's finite path fraction.
    """

    images: dict[str, ImageData]
    projections: tuple[_Projection, ...]
    geometry: str
    camera: dict[str, Any]
    transfer: dict[str, Any] | None
    bands: MultibandImage | None
    coverage: np.ndarray | None
    transmittance: np.ndarray | None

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
        return _volume_plot().RenderResult(Camera.from_dict(self.camera), rgb, self.transmittance, self.coverage)


class ObservationPlan(BoundPost[Observation]):
    """Replay a set of projections and bind a selected output to ImagePost."""

    signature_name = "pynbodyext.calculate.ObservationPlan"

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
    """An observation recipe including a linear render."""

    signature_name = "pynbodyext.calculate.RenderPlan"


@dataclass(frozen=True)
class _SelectOutput(Post[Observation, "ImageData"], name="observation_image"):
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
    """

    _viz_kind: ClassVar[str] = "view_v1"
    camera: Camera
    projections: tuple[_Projection, ...] = ()
    transfer: TransferFunction | None = None
    bands: tuple[str, ...] = _RGB

    def __post_init__(self) -> None:
        if not isinstance(self.camera, Camera):
            raise TypeError("Supply a Camera for the view.")
        if self.transfer is not None and not isinstance(self.transfer, _volume_plot().TransferFunction):
            raise TypeError("Supply a TransferFunction for rendering.")
        if (
            not isinstance(self.bands, (list, tuple))
            or len(self.bands) != 3
            or len({_name(b) for b in self.bands}) != 3
        ):
            raise ValueError("Supply three distinct band names in RGB order.")
        object.__setattr__(self, "bands", tuple(self.bands))
        outputs: set[str] = set()
        validated: list[_Projection] = []
        for item in self.projections:
            if not isinstance(item, (list, tuple)) or len(item) != 4:
                raise ValueError("Each projection requires an output, statistic, field and optional weight.")
            output, statistic, field, weight = item
            if _name(output) in outputs:
                raise ValueError("Supply distinct projection names.")
            if statistic not in (*_WEIGHTED, *_UNWEIGHTED):
                if (
                    not isinstance(statistic, str)
                    or not statistic.startswith("p")
                    or Percentile.valid(statistic) is None
                ):
                    raise ValueError(f"Unknown projection statistic {statistic!r}.")
            if weight is not None and statistic in _UNWEIGHTED:
                raise ValueError(f"{statistic} does not accept a weight.")
            outputs.add(output)
            validated.append((output, statistic, _name(field), _name(weight) if weight is not None else None))
        object.__setattr__(self, "projections", tuple(validated))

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
            if parsed is None or key.count("@") > 1 or any(c.isspace() for c in key):
                raise ValueError(f"Expected field.statistic[@weight], got {key!r}.")
            field, transforms, token, weight = parsed
            if transforms:
                raise ValueError(f"Projection queries require an explicit scalar field, got {key!r}.")
            mode = _ALIASES.get(token.lower(), token.lower())
            items.append((key, mode, field, weight))
        return replace(self, projections=(*self.projections, *items))

    def percentile(self, field: str, percentile: float, *, weight: str | None = None, name: str | None = None) -> Self:
        """Invert the cumulative weighted path at a percentage from 0 through 100."""
        if (
            isinstance(percentile, (bool, np.timedelta64))
            or not isinstance(percentile, (int, float, np.integer, np.floating))
            or not 0 <= percentile <= 100
        ):
            raise ValueError("Expected a finite percentile in [0, 100].")
        token = np.format_float_positional(float(percentile) or 0.0, trim="-")
        return self._add(f"p{token}", field, name, weight)

    def median(self, field: str = "values", *, weight: str | None = None, name: str | None = None) -> Self:
        """Return the lowest field value reaching half the positive path weight."""
        return self.percentile(field, 50, weight=weight, name=f"{field}_median" if name is None else name)

    def rms(self, field: str = "values", *, weight: str | None = None, name: str | None = None) -> Self:
        """Add the root mean square in field units."""
        return self._add("rms", field, name, weight)

    def skewness(self, field: str = "values", *, weight: str | None = None, name: str | None = None) -> Self:
        """Add the dimensionless third standardized population moment."""
        return self._add("skewness", field, name, weight)

    def integral(self, field: str = "values", *, name: str | None = None) -> Self:
        """Add a path integral named after its field by default."""
        return self._add("integral", field, name)

    def mean(self, field: str = "values", *, weight: str | None = None, name: str | None = None) -> Self:
        """Add a path mean, optionally weighted by a second field."""
        return self._add("mean", field, name, weight)

    def variance(self, field: str = "values", *, weight: str | None = None, name: str | None = None) -> Self:
        """Add the population variance with the same path weights as the mean."""
        return self._add("variance", field, name, weight)

    def std(self, field: str = "values", *, weight: str | None = None, name: str | None = None) -> Self:
        """Add the population standard deviation in the original field units."""
        return self._add("std", field, name, weight)

    def weight_integral(self, field: str = "values", *, weight: str | None = None, name: str | None = None) -> Self:
        """Integrate the positive weight over finite field samples, or their length without a weight."""
        return self._add("weight_integral", field, name, weight)

    def minimum(self, field: str = "values", *, name: str | None = None) -> Self:
        """Add the lowest finite cell value along each ray."""
        return self._add("minimum", field, name)

    def maximum(self, field: str = "values", *, name: str | None = None) -> Self:
        """Add the highest finite cell value along each ray."""
        return self._add("maximum", field, name)

    def peak_depth(self, field: str = "values", *, name: str | None = None) -> Self:
        """Locate the first maximum in kpc from the near plane, using the midpoint of a flat peak."""
        return self._add("peak_depth", field, name)

    def coverage(self, field: str = "values", *, name: str | None = None) -> Self:
        """Add a map of the finite path fraction of the specified field."""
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
            "version": 1,
            "camera": self.camera.to_dict(),
            "projections": self.projections,
            "transfer": None if self.transfer is None else self.transfer.to_dict(),
            "bands": self.bands,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Self:
        """Restore one versioned request without importing classes by name."""
        if (
            not isinstance(data, dict)
            or data.keys() != {"version", "camera", "projections", "transfer", "bands"}
            or type(data["version"]) is not int
            or data["version"] != 1
            or not isinstance(data["projections"], (list, tuple))
        ):
            raise ValueError("Expected a version 1 observation request.")
        transfer = None
        if data["transfer"] is not None:
            transfer = _volume_plot().TransferFunction.from_dict(data["transfer"])
        return cls(Camera.from_dict(data["camera"]), tuple(data["projections"]), transfer, data["bands"])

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
        """Share ray segments for all fields and optional RGB. Stars affect only the render."""
        self._check_outputs()
        if (
            isinstance(batch_size, (bool, np.timedelta64))
            or not isinstance(batch_size, (int, np.integer))
            or batch_size < 1
        ):
            raise ValueError("batch_size must be a positive integer.")
        renderer = value.scene() if isinstance(value, VoronoiData) else value
        source = renderer.gas if isinstance(renderer, _volume_plot().JointScene) else renderer
        if not isinstance(source, (VolumeData, _volume_plot().VoronoiVolume)):
            raise TypeError("Supply a Cartesian volume, VoronoiData or a reusable VoronoiVolume.")
        if self.projections and (
            len(self.projections) > 1
            or self.transfer is not None
            or batch_size != 4096
            or self.projections[0][1] not in ("mean", "integral", "coverage")
        ):
            from pynbodyext.plot.volume._observation import observe

            stars = renderer.stars if isinstance(renderer, _volume_plot().JointScene) else None
            images, frame = observe(source, self.camera, self.projections, self.transfer, stars, int(batch_size))
        else:
            # A single output already has a specialized one-pass implementation.
            images = {
                output: source.project(self.camera, field=field, statistic=statistic, weight_field=weight)
                for output, statistic, field, weight in self.projections
            }
            frame = (
                renderer.render(self.camera, self.transfer, batch_size=batch_size)
                if self.transfer is not None
                else None
            )
        return Observation(
            images=images,
            projections=self.projections,
            geometry="cartesian" if isinstance(source, VolumeData) else "voronoi",
            camera=self.camera.to_dict(),
            transfer=None if self.transfer is None else self.transfer.to_dict(),
            bands=None if frame is None else frame.multiband(self.bands),
            transmittance=None if frame is None else frame.transmittance,
            coverage=None if frame is None else frame.coverage,
        )


@dataclass(frozen=True)
class _Observe(Post[Any, Observation], name="observe"):
    """Sign only built-in settings. Scenes and live objects stay outside the recipe."""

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
    """Start an observation with the same physical camera for all outputs."""
    return View(camera)
