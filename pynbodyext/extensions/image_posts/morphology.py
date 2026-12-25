"""Image morphology, segmentation and isophotal measurements."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from pynbodyext.calculate.bins.images import (
    ImageData,
    ImagePost,
    MaskLike,
    _mask_type,  # noqa: F401 - resolve MaskLike on inspection
    _Masked,
    image_type,  # noqa: F401 - resolve ImageData on inspection
)
from pynbodyext.util._type import UnitLike  # noqa: TC001 - public annotations


@dataclass(frozen=True)
class Gini(_Masked, ImagePost[float], name="gini"):
    """Measure inequality of absolute linear fluxes in a segmented image.

    Use apply(image) on a measured ImageData or bind this operation to
    an ImagePlan before running the particle calculation.

    Parameters
    ----------
    mask : array-like of bool, optional
        True selects pixels in image order [row=y, column=x]. A supplied mask is copied.
    surface_brightness : bool, optional
        Multiply values by pixel area before measuring the flux distribution.

    Returns
    -------
    float
        Dimensionless inequality, zero for equal fluxes.

    See Also
    --------
    ImagePlan : Bind operations to a 2-D field via its image property.
    pynbodyext.imaging.image.as_image : Normalize array orientation.

    Notes
    -----
    For n sorted absolute fluxes f_i (i starts at 1) use
    sum((2i-n-1) f_i) / ((n-1) sum(f_i)). Include measured zeros and
    exclude nonfinite pixels. Require n >= 2 and positive total absolute flux.

    Examples
    --------
    >>> from pynbodyext.calculate import Gini
    >>> from pynbodyext.imaging.image import as_image
    >>> image = as_image([[0.0, 0.0], [0.0, 2.0]])
    >>> assert Gini().apply(image) == 1.0
    """

    mask: MaskLike = None
    surface_brightness: bool = False

    def process(self, value: ImageData) -> float:
        """Compute the Gini coefficient of absolute pixel flux within the selected region."""
        return value.gini(mask=self.mask, surface_brightness=self.surface_brightness)


@dataclass(frozen=True)
class M20(_Masked, ImagePost[float], name="m20"):
    """Measure the concentration of the brightest fifth of an image by second moments.

    Use apply(image) on a measured ImageData or bind this operation to
    an ImagePlan before running the particle calculation.

    Parameters
    ----------
    mask : array-like of bool, optional
        True selects pixels in image order [row=y, column=x]. A supplied mask is copied.
    surface_brightness : bool, optional
        Multiply values by pixel area before measuring the flux distribution.

    Returns
    -------
    float
        Base-ten logarithm of the moment ratio.

    See Also
    --------
    ImagePlan : Bind operations to a 2-D field via its image property.
    pynbodyext.imaging.image.as_image : Normalize array orientation.

    Notes
    -----
    About the flux centroid, M_i = f_i |r_i - r_c|². Compute
    log10(sum_bright M_i / sum_all M_i), accumulating whole pixels and
    all ties at the 20% cutoff. Require nonnegative flux and positive total
    moment. A zero numerator gives negative infinity.

    Examples
    --------
    >>> from pynbodyext.calculate import M20
    >>> from pynbodyext.imaging.image import as_image
    >>> image = as_image([[1.0, 0.0], [0.0, 3.0]])
    >>> assert M20().apply(image) < 0
    """

    mask: MaskLike = None
    surface_brightness: bool = False

    def process(self, value: ImageData) -> float:
        """Return the log fraction of the second moment contributed by the brightest 20% of flux."""
        return value.m20(mask=self.mask, surface_brightness=self.surface_brightness)


@dataclass(frozen=True)
class ImageClumps(ImagePost[dict[str, np.ndarray]], name="clumps"):
    """Segment connected bright pixels in an oriented image and measure their morphology.

    Parameters
    ----------
    threshold : scalar
        Inclusive lower cutoff in image units.
    connectivity : {4, 8}, default 8
        Connect edge neighbours only or include diagonals.
    min_pixels : int, default 1
        Minimum number of pixels in a retained region.
    surface_brightness : bool, default False
        Convert surface brightness to pixel flux using pixel areas for the
        morphology calculation.

    Returns
    -------
    dict
        Applying to ImageData yields image-order labels, member counts, Gini and
        M20 per retained region.

    See Also
    --------
    Isophote : Measure one brightness selection without separating components.

    Notes
    -----
    Group finite pixels at or above the cutoff before rejecting small components.
    Connectivity determines whether corner contacts merge regions. For a bin-order
    map select its image first.

    Examples
    --------
    Use a stellar snapshot sim at x = [0.25, 0.75, 1.5] kpc with y = z = 0.5 kpc
    and masses [1, 3, 5] Msol.

    >>> import numpy as np
    >>> from pynbodyext.calculate.bins.images import ImageClumps
    >>> from pynbodyext.calculate import Bin1D
    >>> x = Bin1D("x", edges=[0, 1, 2])
    >>> y = Bin1D("y", edges=[0, 1])
    >>> image = (x @ y)(sim)["mass.sum"].image
    >>> out = ImageClumps(4).apply(image)
    >>> np.testing.assert_array_equal(out["count"], [2])
    """

    threshold: float | UnitLike
    connectivity: int = 8
    min_pixels: int = 1
    surface_brightness: bool = False

    def process(self, value: ImageData) -> dict[str, np.ndarray]:
        """Measure connected regions meeting the brightness threshold and minimum pixel count."""
        return value.clumps(
            self.threshold,
            connectivity=self.connectivity,
            min_pixels=self.min_pixels,
            surface_brightness=self.surface_brightness,
        )


Clumps = ImageClumps


@dataclass(frozen=True)
class Isophote(ImagePost[dict[str, Any]], name="isophote"):
    """Measure the unweighted geometric shape of a brightness-selected image region.

    Parameters
    ----------
    threshold : scalar
        Inclusive lower limit in image units.
    upper : scalar, optional
        Exclusive upper limit for a brightness band.

    Returns
    -------
    dict
        Applying to ImageData returns area, centroid, axis_ratio, ellipticity and
        pa_deg.

    See Also
    --------
    ImageClumps : Measure separate connected regions.

    Notes
    -----
    The selection includes all qualifying pixels, even disconnected ones. Compute
    area moments of the pixel rectangles including their finite widths.
    Ellipticity is one minus the ratio of minor to major RMS extent. A round or
    empty region has no defined position angle.

    Examples
    --------
    Use a stellar snapshot sim at x = [0.25, 0.75, 1.5] kpc with y = z = 0.5 kpc
    and masses [1, 3, 5] Msol.

    >>> import numpy as np
    >>> from pynbodyext.calculate.bins.images import Isophote
    >>> from pynbodyext.calculate import Bin1D
    >>> x = Bin1D("x", edges=[0, 1, 2])
    >>> y = Bin1D("y", edges=[0, 1])
    >>> image = (x @ y)(sim)["mass.sum"].image
    >>> out = Isophote(4).apply(image)
    >>> np.testing.assert_allclose(out["area"], 2)
    >>> np.testing.assert_allclose(out["axis_ratio"], 0.5)
    """

    threshold: float | UnitLike
    upper: float | UnitLike | None = None

    def process(self, value: ImageData) -> dict[str, Any]:
        """Measure the geometry of pixels at or above the threshold and below any upper bound."""
        return value.isophote(self.threshold, upper=self.upper)
