"""Single lens plane with physical surface densities in the selected frame."""

from typing import Any

from pynbody.snapshot import SimSnap

from pynbodyext.calculate.bins.measurements import owned, particle_inputs
from pynbodyext.calculate.bins.measurements.lensing import annular
from pynbodyext.calculate.bins.result import BinNDResult
from pynbodyext.calculate.nodes.properties import PropertyBase
from pynbodyext.calculate.params.fields import Param
from pynbodyext.extensions._shared.parameters import _freeze_lensing
from pynbodyext.extensions.properties._axes import _same_frame

__all__ = ["LensingProfile"]


@PropertyBase.dataclass
class LensingProfile(PropertyBase[dict[str, Any]]):
    """Compute lensing_profile on contiguous Bin1D annuli over rxy.

    Parameters
    ----------
    bins : Bin1D
        Contiguous circular annuli in projected rxy with physical edges in kpc.
    sigma_crit : surface density
        Critical physical density in Msol/kpc². Positive infinity gives zero
        lensing.
    background : surface density, default 0
        Uniform sheet to subtract, in Msol/kpc².

    Returns
    -------
    dict
        .run(sim).value contains sigma and delta_sigma in Msol/kpc² plus
        dimensionless kappa and tangential_shear per annulus.

    See Also
    --------
    lensing_profile : Use previously accumulated annular masses.

    Notes
    -----
    The xy origin sets the lens center. Select the redshift plane,
    viewing direction and full line-of-sight depth on this node or its
    pipeline. Include all mass inside the innermost annulus in that view.
    The inner mass is measured even when the radial axis starts above zero.
    Use lensing_profile for annular data with unknown inner coverage.
    Positive infinity denotes foreground only after checking availability
    and the units of the critical surface density.

    Divide annular mass by annular area and subtract the specified sheet before
    dividing by sigma_crit. Interpret tangential shear as a contrast with the
    enclosed mean.

    Examples
    --------
    Use two 1 Msol gas particles at (0.5, 0.5, 0.5) and (1.5, 0.5, 0.5) kpc.

    >>> import numpy as np
    >>> from pynbodyext.properties import LensingProfile
    >>> from pynbodyext.calculate import Bin1D
    >>> annuli = Bin1D("rxy", edges=[0, 1, 2])
    >>> out = LensingProfile(annuli, 10)(gas)
    >>> np.testing.assert_allclose(out["kappa"], 1 / (10 * np.pi * np.array([1, 3])))
    """

    signature_name = "pynbodyext.properties.LensingProfile"
    signature_version = 1
    bins: Param[BinNDResult]
    sigma_crit: Any
    background: Any = Param.static(default=0.0, kw_only=True)

    def __post_init__(self) -> None:
        _same_frame(self.bins)
        _freeze_lensing(self)

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, Any]:
        """Measure annular surface density, excess density, convergence and tangential shear."""
        return owned(annular(particle_inputs(params.bins), params, sim=sim))
