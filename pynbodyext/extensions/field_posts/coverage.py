"""Measure column coverage on a selected two-dimensional field."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from pynbody.array import SimArray

from pynbodyext.calculate.bins.arrays import Field2D
from pynbodyext.calculate.bins.gas_maps import covering_fraction
from pynbodyext.calculate.nodes.post import Post
from pynbodyext.kernels.coverage import coverage_settings


@dataclass(frozen=True)
class ColumnCoverage(Post[Field2D, dict[str, SimArray]], name="covering_fraction"):
    """Measure annular area coverage from a live or stored column-density field.

    Parameters
    ----------
    threshold : scalar
        Inclusive lower limit, bare in cm^-2.
    radial_edges : array-like
        Increasing radial boundaries in kpc around the origin.
    mask : Boolean array, optional
        True for observed pixels in native bin order.
    pa_deg : float, default 0
        Sector angle from the first axis toward the second, in degrees.
    half_angle_deg : float, default 90
        Half-width of each opposing sector in degrees.

    Returns
    -------
    dict
        Applying to a Field2D yields covered_area and valid_area in kpc² and
        dimensionless covering_fraction per annulus.

    See Also
    --------
    covering_fraction : Apply the same cut to an existing projection.

    Notes
    -----
    Divide the area meeting threshold by the measured area of each selected
    region. A finite zero is a measurement. No observed area gives NaN. Use a
    bin-order mask even when displaying a transposed image.

    Examples
    --------
    Use a stellar snapshot sim at x = [0.25, 0.75, 1.5] kpc with y = z = 0.5 kpc
    and masses [1, 3, 5] Msol.

    >>> import numpy as np
    >>> from pynbodyext.calculate import ColumnCoverage
    >>> from pynbodyext.calculate import Bin1D
    >>> x = Bin1D("x", edges=[0, 1, 2])
    >>> y = Bin1D("y", edges=[0, 1])
    >>> from pynbody.array import SimArray
    >>> from pynbodyext.calculate import Field2D
    >>> field = Field2D((x @ y)(sim), SimArray([[1.0], [3.0]], "cm^-2"))
    >>> out = ColumnCoverage(2, [0, 2]).apply(field)
    >>> np.testing.assert_allclose(out["covering_fraction"], [0.5])
    """

    family = "field"
    threshold: Any
    radial_edges: Any
    mask: Any = None
    pa_deg: float = 0.0
    half_angle_deg: float = 90.0

    def __post_init__(self) -> None:
        cut, edges = coverage_settings(self.threshold, self.radial_edges, self.pa_deg, self.half_angle_deg)
        object.__setattr__(self, "threshold", cut)
        object.__setattr__(self, "radial_edges", tuple(map(float, edges)))
        if self.mask is not None:
            if np.ma.is_masked(self.mask):
                raise ValueError("A mask cannot contain missing entries.")
            mask = np.asarray(self.mask)
            if mask.ndim != 2 or mask.dtype.kind != "b":
                raise ValueError("mask must be a two-dimensional boolean array in bin order.")
            object.__setattr__(self, "mask", tuple(map(tuple, mask.tolist())))

    def process(self, value: Field2D) -> dict[str, SimArray]:
        """Measure the area fraction meeting the column threshold in each selected annulus or sector."""
        if not isinstance(value, Field2D):
            raise TypeError("ColumnCoverage requires a measured 2-D column field.")
        return covering_fraction(
            value,
            self.threshold,
            self.radial_edges,
            mask=self.mask,
            pa_deg=self.pa_deg,
            half_angle_deg=self.half_angle_deg,
        )
