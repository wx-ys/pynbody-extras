"""Select a projected map or image and apply connected-component segmentation."""

from collections.abc import Mapping
from typing import Any

import numpy as np

from pynbodyext.calculate.bins.images import projection_image
from pynbodyext.calculate.nodes.base import CalculatorBase  # noqa: F401 - inherited source annotation
from pynbodyext.calculate.nodes.postprocessors import PostprocessorBase
from pynbodyext.calculate.params.fields import Param  # noqa: F401 - inherited source annotation

__all__ = ["ImageClumps", "segment_image"]


def segment_image(
    data: Any, threshold: Any, *, connectivity: int = 8, min_pixels: int = 1, surface_brightness: bool = False
) -> dict[str, np.ndarray]:
    """Find 4- or 8-connected regions of finite pixels at or above threshold.

    Parameters
    ----------
    data : ImageData or array-like
        Image or typed map to segment. Plain arrays are in row, column order.
    threshold : scalar
        Inclusive lower cutoff in the image field units.
    connectivity : {4, 8}, default 8
        Connect edge neighbours only or also include diagonal neighbours.
    min_pixels : int, default 1
        Minimum component size after thresholding.
    surface_brightness : bool, default False
        Weight by pixel area when evaluating morphology.

    Returns
    -------
    dict
        Image-order integer labels and one count, Gini coefficient and M20 value
        per retained component.

    See Also
    --------
    ParticleClumps : Group particle positions by physical separation.

    Notes
    -----
    Pass ImageData, a typed binned map, or a plain array in image order.
    Thresholds use the original pixel values. With surface_brightness=True
    the morphology statistics weight pixels by physical area. Labels are
    always in image order (row y, column x). Zero denotes background.
    Row i of count, gini and m20 describes label i+1. Undefined morphology
    is NaN, including M20 on signed flux or fewer than two positive pixels.

    Examples
    --------
    An eight-connected image merges two diagonal bright pixels.

    >>> import numpy as np
    >>> from pynbodyext.properties import segment_image
    >>> image = np.eye(2)
    >>> regions = segment_image(image, 0.5)
    >>> np.testing.assert_array_equal(regions["count"], [2])
    """
    from pynbodyext.imaging.image import as_image

    return as_image(data).clumps(
        threshold, connectivity=connectivity, min_pixels=min_pixels, surface_brightness=surface_brightness
    )


@PostprocessorBase.dataclass
class ImageClumps(PostprocessorBase[dict[str, np.ndarray]]):
    """Segment a map or a named field from a projected measurement or bin grid.

    Parameters
    ----------
    threshold : scalar
        Inclusive lower cutoff in image field units.
    field : str, optional
        Named field to select from a multi-field source.
    connectivity : {4, 8}, default 8
        Connect edge neighbours only or also include diagonal neighbours.
    min_pixels : int, default 1
        Minimum component size after thresholding.
    surface_brightness : bool, default False
        Weight by pixel area when evaluating morphology.
    source : calculator
        Upstream image, projection or bin grid.

    Returns
    -------
    dict
        .run(sim).value contains image-order labels and per-component pixel count
        and morphology.

    See Also
    --------
    segment_image : Segment a detached image.

    Notes
    -----
    This adapter preserves the original source and field recipe. For a selected
    image use image.clumps(...) or pynbodyext.calculate.ImageClumps.
    For example, use field="column_density" with a ColumnDensity source,
    or field="mass.sum" with a two-dimensional bin calculator.

    Connect adjacent pixels that meet the threshold and reject components smaller
    than min_pixels. Here each particle contributes 1 kpc³ at nH = 1 cm^-3.

    Examples
    --------
    Use gas at x = 0.5 and 1.5 kpc, y = 0.5 kpc, with opposite z velocities of -10
    and 10 km/s. The xy bin plan sky has edges [0, 1, 2] and [0, 1] kpc.

    >>> import numpy as np
    >>> from pynbodyext.properties import ImageClumps, ColumnDensity
    >>> src = ColumnDensity(sky, "nH")
    >>> groups = ImageClumps(1e20, field="column_density", source=src)(gas)
    >>> np.testing.assert_array_equal(groups["count"], [2])
    """

    signature_name = "pynbodyext.properties.ImageClumps"

    threshold: Any
    field: str | None = None
    connectivity: int = 8
    min_pixels: int = 1
    surface_brightness: bool = False

    def process(self, value: Any) -> dict[str, np.ndarray]:
        """Label connected pixels at or above the threshold in an image or a named projected field."""
        if self.field is not None:
            if isinstance(value, Mapping) and "x_edges" in value and "y_edges" in value:
                value = projection_image(value, self.field)
            else:
                value = value[self.field]
        return segment_image(
            value,
            self.threshold,
            connectivity=self.connectivity,
            min_pixels=self.min_pixels,
            surface_brightness=self.surface_brightness,
        )
