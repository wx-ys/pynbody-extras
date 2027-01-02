"""Read black hole particle fields for the instantaneous feedback model."""

from typing import Any

from pynbody import units
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap

from pynbodyext.calculate.nodes.properties import PropertyBase
from pynbodyext.calculate.params.fields import Param
from pynbodyext.kernels.accretion import black_hole_accretion
from pynbodyext.util._particle_fields import particle_field

__all__ = ["BlackHoleAccretion", "black_hole_accretion"]


@PropertyBase.dataclass
class BlackHoleAccretion(PropertyBase[dict[str, Any]]):
    """Apply black_hole_accretion to an explicitly selected black-hole view.

    Parameters
    ----------
    mass_field : str
        Positive subgrid black hole mass field.
    rate_field : str
        Actual rest-mass inflow rate convertible to Msol/yr.
    radiative_efficiency : float, keyword-only
        Fraction of rest energy radiated, in (0, 1].
    coupling : float, keyword-only
        Fraction of radiated energy coupled to gas.
    bondi_field : str, keyword-only, optional
        Optional Bondi supply rate for state selection.
    transition : tuple, keyword-only, optional
        Four parameters of the capped transition law.
    low_efficiency : float, keyword-only, optional
        Rest-energy fraction coupled below the transition.

    Returns
    -------
    dict
        ``.run(sim).value`` contains Eddington rates in Msol/yr, dimensionless
        ratios, luminosities and feedback powers in erg/s per object.
        A transition adds selection_ratio, threshold, at_transition and
        high_state. The numerical boundary belongs to the high state.

    See Also
    --------
    black_hole_accretion : Use arrays and inspect the transition model.

    Notes
    -----
    Supply a black-hole-only selection. The luminosity is radiative
    efficiency times measured rest-mass inflow times c². The optional
    Bondi supply determines the state only. Use transition and
    low_efficiency together. Recipe version 1 uses the capped power law
    in black_hole_accretion. Model power is instantaneous. It does not
    measure the energy actually deposited over a timestep.

    Examples
    --------
    Create one mock black hole with zero inflow.

    >>> from pynbodyext.properties import BlackHoleAccretion
    >>> import pynbody
    >>> from pynbody.array import SimArray
    >>> bh = pynbody.new(dm=1)
    >>> bh["mass"] = SimArray([1e7], "Msol")
    >>> bh["mdot"] = SimArray([0.0], "Msol yr^-1")
    >>> calc = BlackHoleAccretion("mass", "mdot", radiative_efficiency=0.1, coupling=0.05)
    >>> assert calc(bh)["eddington_ratio"][0] == 0
    """

    signature_name = "pynbodyext.properties.BlackHoleAccretion"
    signature_version = 1

    mass_field: str = Param.static()
    rate_field: str = Param.static()
    radiative_efficiency: float = Param.static(kw_only=True)
    coupling: float = Param.static(kw_only=True)
    bondi_field: str | None = Param.static(default=None, kw_only=True)
    transition: tuple[float, float, float, float] | None = Param.static(default=None, kw_only=True)
    low_efficiency: float | None = Param.static(default=None, kw_only=True)

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, Any]:
        """Derive Eddington ratios, luminosities and feedback powers for the selected black holes."""

        def column(name: str) -> SimArray:
            raw = particle_field(sim, name)
            if not units.has_unit(raw) or raw.shape != (len(sim),):
                raise ValueError(f"{name} requires one physical measurement with units per particle.")
            return raw

        bondi = None if params.bondi_field is None else column(params.bondi_field)
        return black_hole_accretion(
            column(params.mass_field),
            column(params.rate_field),
            radiative_efficiency=params.radiative_efficiency,
            coupling=params.coupling,
            bondi_rate=bondi,
            transition=params.transition,
            low_efficiency=params.low_efficiency,
        )
