"""Coordinate fixed camera views with detached volume and image products."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

from pynbodyext.calculate.bins.images import (
    ImageData as ImageData,  # noqa: TC001 - deferred annotation re-export for volume hosts
    ImagePlan as ImagePlan,
    ProjectionImage as ProjectionImage,
    image_type as image_type,
)
from pynbodyext.util.camera import Camera

if TYPE_CHECKING:
    from pynbodyext.calculate.bins.volumes import VolumeData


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


def project_volume(
    volume: VolumeData, camera: Camera, field: str, weight_field: str | None, statistic: str
) -> ImageData:
    """Apply the common observation policy without constructing an extra calculator."""
    from pynbodyext.imaging.volume._observation import observe
    from pynbodyext.util.rays import projection_statistic

    mode = projection_statistic(statistic, weight_field)
    images, _ = observe(volume, camera, ((statistic, mode, field, weight_field),), None, None, 4096)
    return images[statistic]
