"""Coverage adapters for projected gas measurements."""

from __future__ import annotations

from collections.abc import Mapping  # noqa: TC003 - public annotation
from typing import Any

import numpy as np  # noqa: TC002 - public annotations
from pynbody.array import SimArray  # noqa: TC002 - public annotations

from pynbodyext.kernels import coverage

from . import _projection
from .arrays import Field2D


def covering_fraction(
    result: Mapping[str, Any] | Field2D,
    threshold: Any,
    radial_edges: Any,
    *,
    mask: np.ndarray | None = None,
    pa_deg: float = 0.0,
    half_angle_deg: float = 90.0,
) -> dict[str, SimArray]:
    """Area at or above a column threshold in annuli about the origin.

    Pass a measured column field or a ColumnDensity mapping. Bare thresholds
    are in cm^-2 and radii in kpc. Masks use bin order. Finite measured zeros
    count as valid area. Optional opposing sectors are measured in degrees
    from the first coordinate towards the second.

    Parameters
    ----------
    result : Field2D or mapping
        Column map in bin order, with x_edges, y_edges and pixel_area.
    threshold : scalar
        Inclusive column cut in cm^-2.
    radial_edges : array-like
        Increasing annular boundaries about the origin in kpc.
    mask : ndarray of bool, optional
        True selects observed pixels, with the column shape.
    pa_deg : float, optional
        Sector centre angle measured from x toward y.
    half_angle_deg : float, optional
        Half-width of each opposing sector. 90 uses all azimuths.

    Returns
    -------
    dict of SimArray
        valid_area and covered_area in kpc² and their dimensionless covering_fraction,
        with radial_edges and threshold. No valid area yields NaN.

    See Also
    --------
    ColumnDensity : Project a species into a column map.
    pynbodyext.calculate.ColumnCoverage : Attach coverage to a field plan.

    Notes
    -----
    Assign whole pixels by centre to [R_i, R_{i+1}). Divide the sum of
    valid areas with N >= threshold by the sum of all valid areas.
    Discard nonfinite values. Sectors exclude the undefined azimuth at R=0.

    Examples
    --------
    >>> from pynbody.array import SimArray as A
    >>> from pynbodyext.properties import covering_fraction
    >>> result = dict(
    ...     x_edges=A([0, 1, 3], "kpc"),
    ...     y_edges=A([0, 1], "kpc"),
    ...     column_density=A([[0], [3]], "cm^-2"),
    ...     pixel_area=A([[1], [2]], "kpc^2"),
    ... )
    >>> round(float(covering_fraction(result, 3, [0, 4])["covering_fraction"][0]), 3)
    0.667
    """
    if isinstance(result, Field2D):
        grid = result._require_grid("covering_fraction")
        result = {**_projection.projection_geometry(grid), "column_density": result}
    return coverage.covering_fraction(
        result, threshold, radial_edges, mask=mask, pa_deg=pa_deg, half_angle_deg=half_angle_deg
    )
