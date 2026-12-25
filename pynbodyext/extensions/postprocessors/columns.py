"""Element and ion columns and their projected area coverage."""

from collections.abc import Mapping
from typing import Any

from pynbody.array import SimArray

from pynbodyext.calculate.bins.arrays import Field2D
from pynbodyext.calculate.bins.gas_maps import covering_fraction
from pynbodyext.calculate.nodes.base import CalculatorBase  # noqa: F401 - inherited source annotation
from pynbodyext.calculate.nodes.postprocessors import PostprocessorBase
from pynbodyext.calculate.params.fields import Param  # noqa: F401 - inherited source annotation

__all__ = ["CoveringFraction"]


@PostprocessorBase.dataclass
class CoveringFraction(PostprocessorBase[dict[str, SimArray]]):
    """Apply covering_fraction to a ColumnDensity source in a calculator graph.

    Parameters
    ----------
    threshold : scalar
        Inclusive column cut in cm^-2.
    radial_edges : array-like
        Increasing annular radii in kpc about the origin.
    pa_deg : float, default 0
        Sector direction from the first coordinate toward the second in degrees.
    half_angle_deg : float, default 90
        Half-width of each opposing sector in degrees.
    source : calculator
        ColumnDensity plan with physical pixel areas.

    Returns
    -------
    dict
        .run(sim).value contains valid_area and covered_area in kpc² plus the
        dimensionless covering_fraction per annulus.

    See Also
    --------
    covering_fraction : Work directly with a measured map and optional mask.

    Notes
    -----
    Divide the measured area reaching threshold by the valid area in each region.
    Finite zero columns count towards valid area. Here both particles represent 1
    kpc³ at nH = 1 cm^-3.

    Examples
    --------
    Use gas at x = 0.5 and 1.5 kpc, y = 0.5 kpc, with opposite z velocities of -10
    and 10 km/s. The xy bin plan sky has edges [0, 1, 2] and [0, 1] kpc.

    >>> import numpy as np
    >>> from pynbodyext.properties import CoveringFraction, ColumnDensity
    >>> src = ColumnDensity(sky, "nH")
    >>> out = CoveringFraction(1e20, [0, 2], source=src)(gas)
    >>> np.testing.assert_allclose(out["covering_fraction"], [1])
    """

    signature_name = "pynbodyext.properties.CoveringFraction"

    threshold: Any
    radial_edges: Any
    pa_deg: float = 0.0
    half_angle_deg: float = 90.0

    def process(self, value: Mapping[str, Any] | Field2D) -> dict[str, SimArray]:
        """Measure the area fraction reaching the column threshold in annuli and optional opposing sectors."""
        return covering_fraction(
            value, self.threshold, self.radial_edges, pa_deg=self.pa_deg, half_angle_deg=self.half_angle_deg
        )
