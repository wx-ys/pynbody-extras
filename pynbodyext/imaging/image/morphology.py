"""Galaxy morphology on a caller-supplied segmentation map.

The statistics follow Lotz, Primack & Madau (2004), AJ 128, 163,
equations 6–8 (https://doi.org/10.1086/421849). Supply linear pixel fluxes
or set ``surface_brightness=True`` to integrate over the image's bin areas.
Both measurements operate on individual pixels, so comparisons across
resolutions require care.
"""

from __future__ import annotations

from ._types import MapLike, MaskLike  # noqa: TC001 - runtime morphology annotations
from .data import ImageData, as_image  # noqa: F401 - MapLike and MaskLike reference ImageData
from .ops import MorphologyOps

__all__ = ["MorphologyOps", "gini", "m20"]


def gini(data: MapLike, *, mask: MaskLike = None, surface_brightness: bool = False) -> float:
    """Compute the finite-sample Gini coefficient of absolute pixel flux.

    Parameters
    ----------
    data : ImageData, BinsArray or 2-D array
        Linear pixel fluxes. Absolute values include negative sky residuals.
    mask : image-like of bool, optional
        True selects a galaxy pixel. Non-finite data are excluded and
        selected zeroes count towards the sample size.
    surface_brightness : bool, default False
        Multiply each value by its pixel area before sorting the fluxes.
        Plain arrays have unit-area pixels.

    Returns
    -------
    float
        Zero for equal absolute fluxes, one for flux in a single pixel.
        At least two pixels and positive total absolute flux are required.

    See Also
    --------
    m20 : Measure the second moment of the brightest pixels.
    pynbodyext.calculate.Gini : Bind the same statistic to an image calculator.

    Notes
    -----
    Sort the n selected absolute fluxes f_i from faint to bright.
    The finite-sample statistic is sum((2i-n-1) f_i)/((n-1) sum(f_i)),
    with i starting at one. Aperture and sampling affect the value.

    Examples
    --------
    >>> from pynbodyext.imaging.image.morphology import gini
    >>> gini([[0, 0], [2, 0]])
    1.0
    """
    return as_image(data).process.morphology.gini(mask=mask, surface_brightness=surface_brightness)


def m20(data: MapLike, *, mask: MaskLike = None, surface_brightness: bool = False) -> float:
    """Measure how much of the second moment comes from the brightest pixels.

    The flux centroid minimizes the total second moment. Distances use bin
    centres in a common unit. Include whole pixels in descending flux order
    until at least 20% of the flux is reached, including all ties at the
    cutoff so that flipping the image preserves the result. Both comparisons
    allow relative roundoff of 1e-12 from summing fluxes and differencing edges.

    Parameters
    ----------
    data : ImageData, BinsArray or 2-D array
        Non-negative linear fluxes on a spatial grid. Plain arrays have
        square pixels. If supplied, both axis units must be compatible.
    mask : image-like of bool, optional
        True selects a galaxy pixel. Non-finite data are excluded.
    surface_brightness : bool, default False
        Multiply values by pixel area before ranking and weighting them.

    Returns
    -------
    float
        Base-10 logarithm of the bright-to-total moment ratio. A zero
        numerator gives negative infinity. Zero total flux or zero total
        moment raises ValueError.

    See Also
    --------
    gini : Quantify flux inequality within the same aperture.
    pynbodyext.calculate.M20 : Apply this statistic to a calculated image.

    Notes
    -----
    For flux centroid c and pixel position r_i use M_i = f_i |r_i-c|².
    Return log10(sum_bright M_i / sum_all M_i) including the entire
    boundary group when equal fluxes straddle the cutoff.

    Examples
    --------
    >>> from pynbodyext.imaging.image.morphology import m20
    >>> round(m20([[1, 0], [0, 3]]), 4)
    -0.6021
    """
    return as_image(data).process.morphology.m20(mask=mask, surface_brightness=surface_brightness)
