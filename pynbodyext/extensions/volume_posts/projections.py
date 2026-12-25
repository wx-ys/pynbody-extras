"""Create oriented images from Cartesian slices and camera projections."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, cast

from pynbodyext.calculate.bins._adapters.volume_image import (
    ImageData,
    ImagePlan,
    _FixedView,
    image_plan_type,
    image_type,  # noqa: F401 - resolve ImageData on inspection
)
from pynbodyext.calculate.bins.volumes import VolumeData, VolumePost
from pynbodyext.calculate.nodes.base import CalculatorBase  # noqa: TC001 - public annotations
from pynbodyext.util.camera import Camera  # noqa: F401 - inherited dataclass constructor annotation


class _VolumeImage(VolumePost["ImageData"]):
    def _node_type(self) -> type[ImagePlan]:
        return image_plan_type()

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
        from pynbodyext.calculate.bins._volume_ops import _slice_index

        object.__setattr__(self, "index", _slice_index(self.index))

    def process(self, value: VolumeData) -> ImageData:
        """Extract one indexed plane as an oriented image without integrating along the slice axis."""
        from pynbodyext.calculate.bins._volume_ops import slice_volume

        return slice_volume(value, self.axis, self.index, self.field)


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
