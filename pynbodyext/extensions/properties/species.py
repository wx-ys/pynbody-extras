"""Explicit composition and net energy source conventions for gas particles."""

from typing import Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap

from pynbodyext.calculate.nodes.properties import PropertyBase
from pynbodyext.calculate.params.fields import Param
from pynbodyext.extensions._shared.species import _HYDROGEN, _check_name, provides
from pynbodyext.extensions.properties._gas_composition import (
    _SPECIFIC,
    _check_fraction_source,
    _composition,
    _hydrogen_density,
    _net_rates,
    _physical_field,
    _SpeciesFields,
    _specific_rate,
)
from pynbodyext.kernels.thermochemistry import PROTON as _MP
from pynbodyext.util._particle_fields import gas_scalar

__all__ = ["GasSpecies"]

_ME = units.m_e.in_units("g")
_BASES = {"specific": _SPECIFIC, "volume": "erg cm^-3 s^-1", "nH_squared": "erg cm^3 s^-1", "ne_nH": "erg cm^3 s^-1"}
_OUTPUT_UNITS = {
    **dict.fromkeys(("nH", "ne", *_HYDROGEN), "cm^-3"),
    "cooling_rate": _SPECIFIC,
    "heating_rate": _SPECIFIC,
    "cooling_time": "Gyr",
}


def _specific_loss(sim: SimSnap, params: Any, rho: np.ndarray, densities: dict[str, np.ndarray]) -> np.ndarray:
    """Normalize the signed input to erg/g/s, positive for energy lost by the gas."""
    raw = _physical_field(sim, params.cooling_field, params.cooling_units)
    basis = params.cooling_basis
    loss = gas_scalar(sim, raw, _BASES[basis], signed=True, role=params.cooling_field)
    if params.positive == "heating":
        loss = -loss
    return _specific_rate(loss, basis, rho, densities)


@PropertyBase.dataclass
class GasSpecies(_SpeciesFields, PropertyBase[dict[str, SimArray]]):
    """Convert gas composition and optional cooling rates to physical quantities.

    Parameters
    ----------
    hydrogen_fraction : float, str or tuple
        Total hydrogen mass fraction or element column.
    density_field : str, keyword-only, default rho
        Mass density field.
    density_units : unit-like, keyword-only, optional
        Physical density unit for unlabelled values.
    electron_abundance : str, keyword-only, optional
        Field of electrons per hydrogen nucleus.
    electron_mass_fraction : str, keyword-only, optional
        Alternative field of electron mass per unit gas mass.
    hi_fraction : str, keyword-only, optional
        Neutral atomic hydrogen fraction field.
    hii_fraction : str, keyword-only, optional
        Ionized hydrogen fraction field.
    h2_fraction : str, keyword-only, optional
        Hydrogen fraction bound in molecules.
    fraction_basis : {"hydrogen", "gas"}, keyword-only, default hydrogen
        Normalization of the three hydrogen species fields.
    cooling_field : str, keyword-only, optional
        Signed rate or cooling coefficient field.
    cooling_basis : str, keyword-only, optional
        Specific, volumetric or density-product convention described below.
    positive : {"cooling", "heating"}, keyword-only, optional
        Meaning of positive tabulated rates.
    cooling_units : unit-like, keyword-only, optional
        Unit of unlabelled cooling data.
    thermal_field : str, keyword-only, optional
        Stored gas specific internal energy field.
    thermal_units : unit-like, keyword-only, optional
        Unit of unlabelled specific energies.

    Returns
    -------
    dict
        ``.run(sim).value`` contains nH and requested species in cm^-3 in gas order,
        plus any configured thermal rates and times.

    See Also
    --------
    CGMProfile : Use number densities for gas emission measures.

    Notes
    -----
    hydrogen_fraction is the total hydrogen mass fraction (constant, field
    name or (element table, zero-based column)). Use the proton mass for
    each H nucleus. hi_fraction, hii_fraction and h2_fraction give fractions
    of H nuclei by default, or mass fractions of all gas for
    fraction_basis="gas". nH2 counts molecules, so two nuclei contribute
    one molecule. Unspecified states are omitted. electron_abundance is
    electrons per H nucleus. electron_mass_fraction instead measures electron
    rest mass per gas mass. Number densities are in cm^-3.

    density_field defaults to rho. Supply density_units for unlabelled
    mass densities only. Measurements that separately compute volumes
    still require a physical rho on the snapshot.

    A signed cooling_field requires positive="cooling" or "heating" and
    cooling_basis="specific", "volume", "nH_squared" or "ne_nH". The last
    two denote coefficients multiplied by the respective density products.
    Supply cooling_units for raw values. cooling_rate is signed specific
    energy loss, heating_rate its negative part as a positive magnitude,
    both in erg/g/s. A supplied thermal_field (specific thermal energy)
    enables cooling_time in Gyr, undefined for nonpositive losses. Supply
    thermal_units if the thermal field is unlabelled.

    On a mixed selection results follow sim.gas order. Use .field("ne"),
    .field("nH"), .field("cooling_time") or .field("cooling_rate")
    as calculator inputs. A consumer of cooling_rate reads its own
    thermal_field. Pass cooling_time to use this model's energy. Apply
    selections to the consumer or its pipeline to keep rows aligned.

    Examples
    --------
    Let gas have positive physical rho. Put all hydrogen nuclei in molecules.

    >>> from pynbodyext.properties import GasSpecies
    >>> import numpy as np
    >>> model = GasSpecies(0.7, h2_fraction="molecular")
    >>> from pynbody.array import SimArray
    >>> gas["molecular"] = SimArray(np.ones(len(gas)), "1")
    >>> out = model(gas)
    >>> assert np.allclose(2 * out["nH2"], out["nH"])

    For a signed specific loss with positive cooling, supply the thermal
    energy per unit mass as well. Only the first row cools.

    >>> import pynbody
    >>> cells = pynbody.new(gas=2)
    >>> cells["rho"] = SimArray([1e-26, 1e-26], "g cm^-3")
    >>> cells["loss"] = SimArray([2.0, -2.0], "erg g^-1 s^-1")
    >>> cells["energy"] = SimArray([8.0, 8.0], "erg g^-1")
    >>> model = GasSpecies(
    ...     0.7, cooling_field="loss", cooling_basis="specific", positive="cooling", thermal_field="energy"
    ... )
    >>> times = model(cells)["cooling_time"].in_units("s")
    >>> assert np.isclose(times[0], 4.0) and np.isnan(times[1])
    """

    signature_name = "pynbodyext.properties.GasSpecies"

    hydrogen_fraction: float | str | tuple[str, int]
    density_field: str = Param.static(default="rho", kw_only=True)
    density_units: str | None = Param.static(default=None, kw_only=True)
    electron_abundance: str | None = Param.static(default=None, kw_only=True)
    electron_mass_fraction: str | None = Param.static(default=None, kw_only=True)
    hi_fraction: str | None = Param.static(default=None, kw_only=True)
    hii_fraction: str | None = Param.static(default=None, kw_only=True)
    h2_fraction: str | None = Param.static(default=None, kw_only=True)
    fraction_basis: str = Param.static(default="hydrogen", kw_only=True)
    cooling_field: str | None = Param.static(default=None, kw_only=True)
    cooling_basis: str | None = Param.static(default=None, kw_only=True)
    positive: str | None = Param.static(default=None, kw_only=True)
    cooling_units: str | None = Param.static(default=None, kw_only=True)
    thermal_field: str | None = Param.static(default=None, kw_only=True)
    thermal_units: str | None = Param.static(default=None, kw_only=True)

    def __post_init__(self) -> None:
        _check_name(self.density_field)
        _check_fraction_source(self.hydrogen_fraction)
        if self.fraction_basis not in ("hydrogen", "gas"):
            raise ValueError("fraction_basis must be 'hydrogen' or 'gas'.")
        if self.electron_abundance is not None and self.electron_mass_fraction is not None:
            raise ValueError("Choose one electron convention.")
        for name in (
            self.density_units,
            self.electron_abundance,
            self.electron_mass_fraction,
            self.hi_fraction,
            self.hii_fraction,
            self.h2_fraction,
            self.cooling_field,
            self.thermal_field,
            self.thermal_units,
            self.cooling_units,
        ):
            if name is not None:
                _check_name(name)
        if self.thermal_units is not None and self.thermal_field is None:
            raise ValueError("thermal_units requires thermal_field.")
        if self.cooling_field is None:
            if any(x is not None for x in (self.cooling_basis, self.positive, self.cooling_units, self.thermal_field)):
                raise ValueError("Specify cooling_field before setting cooling options.")
        elif self.cooling_basis not in _BASES or self.positive not in ("cooling", "heating"):
            raise ValueError("Specify cooling_basis and which sign is positive ('cooling' or 'heating').")
        if self.cooling_basis == "ne_nH" and not provides(self, "ne"):
            raise ValueError("ne_nH requires an electron input.")

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, SimArray]:
        """Derive physical species number densities and requested cooling quantities in gas particle order."""
        gas = sim.gas
        if not len(gas):
            return {k: SimArray([], u) for k, u in _OUTPUT_UNITS.items() if provides(self, k)}
        rho, x, nh = _composition(gas, params)
        densities = {"nH": nh}
        per_h = params.fraction_basis == "hydrogen"
        accounted = np.zeros(len(gas))
        for output, parameter in _HYDROGEN.items():
            field = getattr(params, parameter)
            if field is None:
                continue
            fraction = gas_scalar(gas, field, "1")
            if np.any(fraction > 1):
                raise ValueError(f"Fraction {field} exceeds unity.")
            accounted += fraction
            nuclei = densities["nH"] if per_h else rho / _MP
            densities[output] = _hydrogen_density(output, nuclei, fraction)
        # Snapshot fractions may have been independently rounded to float32.
        if np.any(accounted > (1 if per_h else x) * (1 + 4 * np.finfo(np.float32).eps)):
            raise ValueError("Supplied species exceed the hydrogen budget.")
        if params.electron_abundance is not None:
            densities["ne"] = densities["nH"] * gas_scalar(gas, params.electron_abundance, "1")
        if params.electron_mass_fraction is not None:
            xe = gas_scalar(gas, params.electron_mass_fraction, "1")
            if np.any(xe > 1):
                raise ValueError("Electron mass fraction exceeds unity.")
            densities["ne"] = rho * xe / _ME
        result = {name: SimArray(values, "cm^-3") for name, values in densities.items()}
        if params.cooling_field is not None:
            loss = _specific_loss(gas, params, rho, densities)
            result.update(_net_rates(gas, params, loss))
        return result
