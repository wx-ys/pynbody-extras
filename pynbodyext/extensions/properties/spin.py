"""Component angular momentum and orientation in a shared particle frame."""

from typing import Any

from numpy.typing import ArrayLike
from pynbody.snapshot import SimSnap

from pynbodyext.calculate.bins._measurements._spin import measure
from pynbodyext.calculate.bins._particle_inputs import optional_particle_inputs
from pynbodyext.calculate.bins.result import BinNDResult
from pynbodyext.calculate.nodes.base import CalculatorBase
from pynbodyext.calculate.nodes.properties import PropertyBase
from pynbodyext.calculate.params.fields import Param

__all__ = ["SpinProfile"]


@PropertyBase.dataclass
class SpinProfile(PropertyBase[dict[str, Any]]):
    """Measure one component's angular momentum relative to a reference.

    Parameters
    ----------
    reference : array-like or calculator
        A finite, nonzero three-vector in the active frame. A calculator
        such as AngMomVec can measure a different component.
    component : boolean mask or filter, optional
        Select the target particles in the shared input. The reference
        and radial bins see the full input before this mask is applied.
    bins : Bin1D, optional
        Use an unfiltered radial axis ("r" or "rxy") in the same frame.
        Supply edges, lows and highs in the radial field's current units.
        For other units use bounds such as vmin="0 pc", vmax="1500 pc"
        with nbins. Omit bins for one integrated measurement.

    Returns
    -------
    dict
        ``.run(sim).value`` returns particle count, mass in Msol, angular_momentum in Msol kpc km/s,
        specific_angular_momentum in kpc km/s, angle_deg and
        retrograde_fraction. Profiles add r_min and r_max in kpc and have
        one row per shell. Vectors have a final axis of length three.

    See Also
    --------
    AngMomVec : Supply the reference spin of another component.

    Notes
    -----
    The total spin is the sum of m (r cross v). The specific spin is this
    vector divided by the total mass. Only negative projected spins count
    as retrograde, and the denominator includes all selected mass. At zero
    mass both the fraction and specific spin are NaN. A zero total spin
    has no angle, even if the retrograde fraction is well defined.
    Apply centering, wrapping and velocity shifts to this calculator or
    its enclosing Pipeline so all components share one frame.

    Examples
    --------
    For prograde stars rotating about +z in their rest frame, check the opposite
    component.

    >>> from pynbodyext.properties import SpinProfile
    >>> profile = SpinProfile([0, 0, 1])(stars)
    >>> assert profile["retrograde_fraction"] == 0
    """

    signature_name = "pynbodyext.properties.SpinProfile"

    reference: Param[ArrayLike]
    component: Param[ArrayLike | None] = Param(default=None, kw_only=True)
    bins: Param[BinNDResult | None] = Param(default=None, kw_only=True)

    def __post_init__(self) -> None:
        for name in ("reference", "component", "bins"):
            node = getattr(self, name)
            if isinstance(node, CalculatorBase) and node.scope.transforms:
                raise ValueError(f"Apply transforms to SpinProfile or its Pipeline instead of {name}.")

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, Any]:
        """Measure angular momentum, alignment and retrograde fraction for the chosen component."""
        return measure(sim, optional_particle_inputs(params.bins), params.reference, params.component)
