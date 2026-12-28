"""Black-hole luminosities and instantaneous feedback with explicit model parameters."""

from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from pynbody import units
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap

from pynbodyext.calculate.nodes.properties import PropertyBase
from pynbodyext.calculate.params.fields import Param
from pynbodyext.kernels.catalogue import column_values, quantity_value
from pynbodyext.kernels.gas import _C_CGS, _THOMSON_CM2
from pynbodyext.util._particle_fields import gas_scalar

__all__ = ["BlackHoleAccretion", "black_hole_accretion"]

# Thomson scattering in fully ionized hydrogen, per Msol, in erg/s.
_EDDINGTON = (
    4
    * np.pi
    * units.G.in_units("cm^3 g^-1 s^-2")
    * units.Msol.in_units("g")
    * units.m_p.in_units("g")
    * _C_CGS
    / _THOMSON_CM2
)
_REST_POWER = units.Unit("Msol yr^-1").ratio("g s^-1") * _C_CGS**2


def _fraction(value: float, name: str) -> float:
    x = quantity_value(value, "1", name)
    if np.ma.is_masked(value) or not 0 <= x <= 1:
        raise ValueError(f"{name} must lie in [0, 1].")
    return x


def _threshold(mass: np.ndarray, transition: tuple[float, float, float, float]) -> np.ndarray:
    if len(transition) != 4:
        raise ValueError("transition needs a normalization, pivot mass, exponent and ceiling.")
    norm, pivot, exponent, cap = (
        quantity_value(value, unit, "transition")
        for value, unit in zip(transition, ("1", "Msol", "1", "1"), strict=True)
    )
    if min(norm, pivot, cap) <= 0 or exponent < 0:
        raise ValueError("Require positive normalization, pivot, ceiling and nonnegative exponent.")
    # The ceiling is finite even for extreme extrapolations.
    with np.errstate(over="ignore", under="ignore"):
        return np.minimum(norm * (mass / pivot) ** exponent, cap)


def black_hole_accretion(
    mass: ArrayLike,
    accretion_rate: ArrayLike,
    *,
    radiative_efficiency: float,
    coupling: float,
    bondi_rate: ArrayLike | None = None,
    transition: tuple[float, float, float, float] | None = None,
    low_efficiency: float | None = None,
) -> dict[str, SimArray | np.ndarray]:
    """Compute black hole luminosity and model feedback from rest-mass inflow.

    Parameters
    ----------
    mass : array-like
        Positive subgrid black hole mass in solar masses.
    accretion_rate : array-like
        Matching actual rest-mass inflow in Msol/yr.
    radiative_efficiency : float, keyword-only
        Fraction of rest energy radiated, in (0, 1].
    coupling : float, keyword-only
        Fraction of radiated energy coupled to gas.
    bondi_rate : array-like, keyword-only, optional
        Alternative supply for state selection in Msol/yr.
    transition : tuple, keyword-only, optional
        Four parameters of the capped transition law.
    low_efficiency : float, keyword-only, optional
        Rest-energy fraction coupled below the transition.

    Returns
    -------
    dict
        Per-object eddington_rate (Msol/yr), eddington_ratio, luminosities and
        feedback_power (erg/s) following the mass array shape.

    See Also
    --------
    BlackHoleAccretion : Read the rates from a particle selection.

    Notes
    -----
    Bare masses are in Msol and rates in Msol/yr. Use positive masses and
    nonnegative rates. L_bol = radiative_efficiency * Mdot * c², without a
    luminosity cap. The Eddington ratio uses this same measured rate. The
    default model power is coupling * L_bol. No duty cycle is assumed.

    Optionally set transition=(normalization, pivot_Msol, exponent, ceiling)
    and low_efficiency. High state requires rate / Mdot_Edd >=
    min(normalization * (mass / pivot_Msol)**exponent, ceiling). Only this
    comparison uses the Bondi rate when given. In low state the model power
    is low_efficiency * Mdot * c². Both powers describe instantaneous rates.
    Actual deposited energy requires a history of injection events.

    Examples
    --------
    Check a dormant black hole of ten million solar masses.

    >>> from pynbodyext.properties import black_hole_accretion
    >>> out = black_hole_accretion([1e7], [0], radiative_efficiency=0.1, coupling=0.05)
    >>> assert out["feedback_power"][0] == 0
    """
    epsilon = _fraction(radiative_efficiency, "radiative_efficiency")
    fraction = _fraction(coupling, "coupling")
    if epsilon == 0:
        raise ValueError("radiative_efficiency must be positive.")
    if (transition is None) != (low_efficiency is None):
        raise ValueError("Supply transition and low_efficiency together.")
    m = column_values(mass, "mass", "Msol")
    if not np.isfinite(m).all() or np.any(m <= 0):
        raise ValueError("Black-hole masses must be finite and positive.")

    def rates(values: ArrayLike, name: str) -> np.ndarray:
        arr = column_values(values, name, "Msol yr^-1")
        if arr.shape != m.shape or not np.isfinite(arr).all() or np.any(arr < 0):
            raise ValueError(f"{name} requires one finite nonnegative rate per mass.")
        return arr

    mdot = rates(accretion_rate, "accretion_rate")
    edd = _EDDINGTON * m
    rate_edd = edd / (epsilon * _REST_POWER)
    ratio = mdot / rate_edd
    luminosity = mdot * (epsilon * _REST_POWER)
    power = fraction * luminosity
    result: dict[str, SimArray | np.ndarray] = {
        "eddington_rate": SimArray(rate_edd, "Msol yr^-1"),
        "eddington_luminosity": SimArray(edd, "erg s^-1"),
        "eddington_ratio": SimArray(ratio, "1"),
        "bolometric_luminosity": SimArray(luminosity, "erg s^-1"),
    }
    if bondi_rate is not None:
        ratio = rates(bondi_rate, "bondi_rate") / rate_edd
        result["bondi_ratio"] = SimArray(ratio, "1")
    if transition is not None and low_efficiency is not None:
        low = _fraction(low_efficiency, "low_efficiency")
        threshold = _threshold(m, transition)
        high = ratio >= threshold
        result["threshold"] = SimArray(threshold, "1")
        result["high_state"] = high
        power = np.where(high, power, mdot * (low * _REST_POWER))
    result["feedback_power"] = SimArray(power, "erg s^-1")
    return result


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

    mass_field: str = Param.static()
    rate_field: str = Param.static()
    radiative_efficiency: float = Param.static(kw_only=True)
    coupling: float = Param.static(kw_only=True)
    bondi_field: str | None = Param.static(default=None, kw_only=True)
    transition: tuple[float, float, float, float] | None = Param.static(default=None, kw_only=True)
    low_efficiency: float | None = Param.static(default=None, kw_only=True)

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, Any]:
        """Derive Eddington ratios, luminosities and feedback powers for the selected black holes."""
        bondi = None if params.bondi_field is None else gas_scalar(sim, params.bondi_field, "Msol yr^-1")
        return black_hole_accretion(
            gas_scalar(sim, params.mass_field, "Msol", positive=True),
            gas_scalar(sim, params.rate_field, "Msol yr^-1"),
            radiative_efficiency=params.radiative_efficiency,
            coupling=params.coupling,
            bondi_rate=bondi,
            transition=params.transition,
            low_efficiency=params.low_efficiency,
        )
