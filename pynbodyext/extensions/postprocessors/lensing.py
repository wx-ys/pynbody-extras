"""Single lens plane with physical surface densities in the selected frame."""

from collections.abc import Mapping
from typing import Any

from pynbodyext.calculate.nodes.base import CalculatorBase  # noqa: F401 - inherited source annotation
from pynbodyext.calculate.nodes.postprocessors import PostprocessorBase
from pynbodyext.calculate.params.fields import Param  # noqa: F401 - inherited source annotation
from pynbodyext.extensions._shared.parameters import _freeze_lensing
from pynbodyext.kernels.lensing import lensing_map

__all__ = ["LensingMap"]


@PostprocessorBase.dataclass
class LensingMap(PostprocessorBase[dict[str, Any]]):
    """Apply lensing_map to a projected mass deposit.

    Parameters
    ----------
    sigma_crit : surface density
        Critical physical density in Msol/kpc². Positive infinity gives zero
        lensing.
    background : surface density, default 0
        Uniform sheet to subtract, in Msol/kpc².
    source : calculator
        ParticleDeposit of mass onto a physical two-dimensional grid.

    Returns
    -------
    dict
        .run(sim).value contains physical surface densities in Msol/kpc² and
        dimensionless convergence kappa in bin order.

    See Also
    --------
    lensing_geometry : Determine the critical density from redshifts.

    Notes
    -----
    Apply kappa = (surface density - background)/sigma_crit after projecting the
    chosen mass and depth. The example uses unit solar masses with one particle
    per square kpc. Pixel areas and edge arrays belong to the returned
    map. Missing surface densities give unknown convergence. Use a valid
    surface-density scale even for a foreground source.

    Examples
    --------
    Use gas at x = 0.5 and 1.5 kpc, y = 0.5 kpc, with opposite z velocities of -10
    and 10 km/s. The xy bin plan sky has edges [0, 1, 2] and [0, 1] kpc.

    >>> import numpy as np
    >>> from pynbodyext.properties import LensingMap, ParticleDeposit
    >>> node = LensingMap(10, source=ParticleDeposit(sky))
    >>> np.testing.assert_allclose(node(gas)["kappa"], 0.1)
    """

    signature_name = "pynbodyext.properties.LensingMap"
    signature_version = 1
    sigma_crit: Any
    background: Any = 0.0

    def __post_init__(self) -> None:
        _freeze_lensing(self)

    def process(self, value: Mapping[str, Any]) -> dict[str, Any]:
        """Convert a projected mass deposit to convergence using the background and critical surface density."""
        return lensing_map(value, self.sigma_crit, background=self.background)
