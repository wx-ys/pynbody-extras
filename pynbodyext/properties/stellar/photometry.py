"""Stellar growth curves and the shape of regions selected by surface brightness."""

from typing import Any

from pynbodyext.extensions._shared.axes import stellar_axis as stellar_axis
from pynbodyext.extensions.properties.photometry import StellarPhotometry
from pynbodyext.util._module_aliases import legacy_names as _legacy_names

__all__ = ["StellarPhotometry", "isophote_shape"]


def isophote_shape(
    data: Any, threshold: Any, *, upper: Any = None, x_edges: Any = None, y_edges: Any = None
) -> dict[str, Any]:
    """Area and unweighted geometric shape of a surface-brightness selection.

    Parameters
    ----------
    data : array-like
        Brightness image with shape (ny, nx).
    threshold : scalar
        Inclusive lower limit in the image units.
    upper : scalar, optional
        Exclusive upper limit for an isophotal band.
    x_edges : array-like, optional
        Increasing pixel boundaries along columns, length nx + 1.
    y_edges : array-like, optional
        Increasing pixel boundaries along rows, length ny + 1.

    Returns
    -------
    dict
        Selected area in squared edge units, centroid,
        axis_ratio, ellipticity and pa_deg.

    See Also
    --------
    segment_image : Separate disconnected regions before studying their morphology.

    Notes
    -----
    Pass a 2-D image in (row y, column x) order. Include every finite pixel
    at or above threshold, or in [threshold, upper) for a brightness band.
    Edges default to unit pixels starting at zero. Supply both axes in common
    coordinates or as compatible SimArrays. First and second moments integrate
    each rectangle, including its finite width. Ellipticity is 1-b/a from
    principal RMS lengths. Position angles run from +x towards +y modulo
    180 degrees and are undefined for round or empty selections.

    Examples
    --------
    A uniform rectangle twice as wide as it is high has axis ratio one half.

    >>> import numpy as np
    >>> from pynbodyext.properties import isophote_shape
    >>> shape = isophote_shape([[1.0, 1.0]], 1)
    >>> np.testing.assert_allclose(shape["axis_ratio"], 0.5)
    >>> np.testing.assert_allclose(shape["area"], 2)
    """
    from pynbodyext.imaging.image.isophotes import isophote_shape as measure_shape

    return measure_shape(data, threshold, upper=upper, x_edges=x_edges, y_edges=y_edges)


_legacy_names(__name__)
