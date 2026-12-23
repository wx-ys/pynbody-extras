"""Post operations for one image. Resolve image types on demand for calculator nodes and stored values."""

from __future__ import annotations

from collections.abc import Mapping  # noqa: TC003 - public image metadata
from dataclasses import dataclass, replace
from functools import cache
from typing import TYPE_CHECKING, Any, Generic, TypeVar, cast

import numpy as np

from pynbodyext.calculate.interfaces import register_node_factory
from pynbodyext.calculate.nodes.base import CalculatorBase  # noqa: TC001 - public annotations
from pynbodyext.calculate.nodes.post import BoundPost, Post, PostNamespace
from pynbodyext.util._image_views import image_views
from pynbodyext.util._type import ImageWidth, UnitLike  # noqa: TC001 - public annotations

if TYPE_CHECKING:
    from pynbodyext.imaging.image import ImageData
    from pynbodyext.imaging.image._types import MaskLike
else:
    from typing import ForwardRef

    # Loading the calculator must leave the drawing stack unloaded.
    ImageData = ForwardRef("image_type()")
    MaskLike = ForwardRef("_mask_type()")


def _mask_type() -> Any:
    from pynbodyext.imaging.image._types import MaskLike

    return MaskLike


T = TypeVar("T")


def _restore_image(payload: dict[str, Any]) -> ImageData:
    from pynbodyext.imaging.image.ops import ImageOp

    payload["ops"] = tuple(ImageOp(name, params) for name, params in payload["ops"])
    return image_type()(**payload)


register_node_factory("image_v1", _restore_image)


@cache
def image_type() -> type[ImageData]:
    """Resolve the image class without loading the plotting stack at startup."""
    from pynbodyext.imaging.image import ImageData

    return ImageData


def _install_post_view() -> None:
    from pynbodyext.imaging.image import ImageData
    from pynbodyext.imaging.image.ops import ImageOps

    if "post" not in ImageData.views():

        class PluginView(ImageOps):
            def __dir__(self) -> list[str]:
                return sorted(ImagePost.available())

            def __getattr__(self, name: str) -> Any:
                return getattr(PostNamespace(ImagePost.available, self.image), name)

        ImageData.register_ops("post", PluginView)


class ImagePost(Post["ImageData", T], Generic[T]):
    """Declare a reusable operation on an oriented ImageData."""

    family = "image"

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if cls.__module__ != __name__:
            image_type()

    def apply(self, value: ImageData) -> T:
        if not isinstance(value, image_type()):
            raise TypeError("ImagePost requires an ImageData. Select a 2-D field and use .image.")
        pixels = value.data.view()
        pixels.flags.writeable = False
        return super().apply(replace(value, data=pixels, extent=None))


class ImagePlan(BoundPost["ImageData"]):
    """A calculator that produces an image and supports further operations."""

    signature_name = "pynbodyext.calculate.ImagePlan"

    @property
    def post(self) -> PostNamespace:
        return PostNamespace(ImagePost.available, self)

    def psf(self, *, fwhm: ImageWidth, mask: MaskLike = None) -> ImagePlan:
        return PSF(fwhm, mask)(self)

    def smooth(self, *, sigma: ImageWidth, mask: MaskLike = None) -> ImagePlan:
        return Smooth(sigma, mask)(self)

    def noise(self, *, sigma: float, seed: int, mask: MaskLike = None) -> ImagePlan:
        return Noise(sigma, seed, mask)(self)

    def gini(self, *, mask: MaskLike = None, surface_brightness: bool = False) -> BoundPost[float]:
        return Gini(mask, surface_brightness)(self)

    def m20(self, *, mask: MaskLike = None, surface_brightness: bool = False) -> BoundPost[float]:
        return M20(mask, surface_brightness)(self)

    def isophote(
        self, threshold: float | UnitLike, *, upper: float | UnitLike | None = None
    ) -> BoundPost[dict[str, Any]]:
        return Isophote(threshold, upper)(self)

    def clumps(
        self,
        threshold: float | UnitLike,
        *,
        connectivity: int = 8,
        min_pixels: int = 1,
        surface_brightness: bool = False,
    ) -> BoundPost[dict[str, np.ndarray]]:
        return ImageClumps(threshold, connectivity, min_pixels, surface_brightness)(self)


class ImageTransform(ImagePost["ImageData"]):
    """Preserve image capabilities when a plugin produces another image."""

    def _node_type(self) -> type[ImagePlan]:
        return ImagePlan

    def __call__(self, source: CalculatorBase[Any, ImageData]) -> ImagePlan:
        return cast("ImagePlan", super().__call__(source))


@dataclass(frozen=True)
class AsImage(Post[Any, "ImageData"], name="as_image"):
    def _node_type(self) -> type[ImagePlan]:
        return ImagePlan

    def process(self, value: Any) -> ImageData:
        return value.image


class _Masked:
    mask: MaskLike

    def __post_init__(self) -> None:
        if self.mask is not None:
            from pynbodyext.imaging.image._arrays import aligned_mask

            # Preserve (row, column) orientation through signature round trips.
            mask = np.array(aligned_mask(self.mask), copy=True)
            mask.flags.writeable = False
            object.__setattr__(self, "mask", mask)


@dataclass(frozen=True)
class PSF(_Masked, ImageTransform, name="psf"):
    fwhm: ImageWidth
    mask: MaskLike = None

    def process(self, value: ImageData) -> ImageData:
        return value.psf(fwhm=self.fwhm, mask=self.mask)


@dataclass(frozen=True)
class Smooth(_Masked, ImageTransform, name="smooth"):
    sigma: ImageWidth
    mask: MaskLike = None

    def process(self, value: ImageData) -> ImageData:
        return value.smooth(sigma=self.sigma, mask=self.mask)


@dataclass(frozen=True)
class Noise(_Masked, ImageTransform, name="noise"):
    sigma: float
    seed: int
    mask: MaskLike = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("Supply a nonnegative integer seed")

    def process(self, value: ImageData) -> ImageData:
        return value.noise(sigma=self.sigma, seed=self.seed, mask=self.mask)


@dataclass(frozen=True)
class Gini(_Masked, ImagePost[float], name="gini"):
    mask: MaskLike = None
    surface_brightness: bool = False

    def process(self, value: ImageData) -> float:
        return value.gini(mask=self.mask, surface_brightness=self.surface_brightness)


@dataclass(frozen=True)
class M20(_Masked, ImagePost[float], name="m20"):
    mask: MaskLike = None
    surface_brightness: bool = False

    def process(self, value: ImageData) -> float:
        return value.m20(mask=self.mask, surface_brightness=self.surface_brightness)


@dataclass(frozen=True)
class ImageClumps(ImagePost[dict[str, np.ndarray]], name="clumps"):
    """Segment one oriented image and measure Gini and M20 for each component."""

    threshold: float | UnitLike
    connectivity: int = 8
    min_pixels: int = 1
    surface_brightness: bool = False

    def process(self, value: ImageData) -> dict[str, np.ndarray]:
        return value.clumps(
            self.threshold,
            connectivity=self.connectivity,
            min_pixels=self.min_pixels,
            surface_brightness=self.surface_brightness,
        )


Clumps = ImageClumps


@dataclass(frozen=True)
class Isophote(ImagePost[dict[str, Any]], name="isophote"):
    """Measure a surface-brightness selection, including finite pixel widths."""

    threshold: float | UnitLike
    upper: float | UnitLike | None = None

    def process(self, value: ImageData) -> dict[str, Any]:
        return value.isophote(self.threshold, upper=self.upper)


def projection_image(result: Mapping[str, Any], field: str, *, band: str | None = None) -> ImageData:
    """Read a named map in bin order, retaining physical pixel edges."""
    legacy = {"x_axis", "y_axis", "x_edges", "y_edges"}
    if legacy <= result.keys():
        horizontal, vertical = result["x_axis"], result["y_axis"]
        x, y = result["x_edges"], result["y_edges"]
        if "axes" in result and "edges" in result and len(result["axes"]) == 2:
            if (
                tuple(result["axes"]) != (horizontal, vertical)
                or len(result["edges"]) != 2
                or any(
                    getattr(a, "units", None) != getattr(b, "units", None) or not np.array_equal(a, b)
                    for a, b in zip((x, y), result["edges"], strict=True)
                )
            ):
                raise ValueError("The two projected grid descriptions conflict.")
    elif not legacy.intersection(result) and len(result.get("axes", ())) == 2 and len(result.get("edges", ())) == 2:
        horizontal, vertical = result["axes"]
        x, y = result["edges"]
    else:
        raise ValueError("An image requires a two-dimensional projected grid.")
    values = result[field] if band is None else result["bands"][band][field]
    if np.ndim(values) != 2:
        raise ValueError(f"{field!r} is not a projection map.")
    data = np.asarray(values)
    unit = getattr(values, "units", None)
    if np.ma.isMaskedArray(values):
        data = np.where(np.ma.getmaskarray(values), np.nan, data)
        if unit is None:
            unit = getattr(values.data, "units", None)
    return image_type()(
        data=data.T,
        x_edges=np.asarray(x),
        y_edges=np.asarray(y),
        x_units=getattr(x, "units", None),
        y_units=getattr(y, "units", None),
        x_label=horizontal,
        y_label=vertical,
        label=field if band is None else f"{band}.{field}",
        units=unit,
    )


@dataclass(frozen=True)
class ProjectionImage(Post[dict[str, Any], "ImageData"], name="projection_image"):
    """Adapt an already measured projection, optionally selecting a named energy band."""

    field: str
    band: str | None = None

    def _node_type(self) -> type[ImagePlan]:
        return ImagePlan

    def __call__(self, source: CalculatorBase[Any, dict[str, Any]]) -> ImagePlan:
        return cast("ImagePlan", super().__call__(source))

    def process(self, value: dict[str, Any]) -> ImageData:
        return projection_image(value, self.field, band=self.band)


# A direct Voronoi projection can create ImageData before any bin is measured.
image_views.on_import(_install_post_view)
