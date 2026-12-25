"""Explicit composition and net energy source conventions for gas particles."""

from typing import Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap

from pynbodyext.calculate import Param, PostprocessorBase, PropertyBase
from pynbodyext.util._integers import check_integer
from pynbodyext.util._particle_fields import gas_scalar

__all__ = ["GasSpecies", "GasSpeciesField"]

_MP = units.m_p.in_units("g")
_ME = units.m_e.in_units("g")
_SPECIFIC = "erg g^-1 s^-1"
_BASES = {"specific": _SPECIFIC, "volume": "erg cm^-3 s^-1", "nH_squared": "erg cm^3 s^-1", "ne_nH": "erg cm^3 s^-1"}
_HYDROGEN = {"nHI": "hi_fraction", "nHII": "hii_fraction", "nH2": "h2_fraction"}
_OUTPUT_UNITS = {
    **dict.fromkeys(("nH", "ne", *_HYDROGEN), "cm^-3"),
    "cooling_rate": _SPECIFIC,
    "heating_rate": _SPECIFIC,
    "cooling_time": "Gyr",
}


def _check_name(name: Any) -> None:
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Supply a nonempty gas field name.")


def _hydrogen(sim: SimSnap, source: Any) -> np.ndarray:
    if isinstance(source, tuple):
        field, i = source
        with sim.lazy_derive_off:
            table = sim[field]
        if table.ndim != 2 or table.shape[1] <= i:
            raise ValueError(f"Expected an element table with column {i} in {field}.")
        return gas_scalar(sim, table[:, i], "1", role=field)
    if isinstance(source, str):
        return gas_scalar(sim, source, "1")
    return np.full(len(sim), source, dtype=float)


def _physical_field(sim: SimSnap, field: str, raw_units: str | None) -> SimArray:
    """A declared unit fills missing dimensions but never overwrites a physical unit."""
    with sim.lazy_derive_off:
        raw = sim[field]
    if units.has_unit(raw) and not raw.units.is_dimensionless():
        if raw_units is not None:
            raise ValueError(f"Cannot override physical units for {field}.")
        return raw
    if raw_units is None:
        raise ValueError(f"Raw values of {field} require explicit units.")
    return SimArray(np.asarray(raw), raw_units)


def _specific_loss(sim: SimSnap, params: Any, rho: np.ndarray, densities: dict[str, np.ndarray]) -> np.ndarray:
    """Normalize the signed input to erg/g/s, positive for energy lost by the gas."""
    raw = _physical_field(sim, params.cooling_field, params.cooling_units)
    basis = params.cooling_basis
    loss = gas_scalar(sim, raw, _BASES[basis], signed=True, role=params.cooling_field)
    if params.positive == "heating":
        loss = -loss
    if basis == "specific":
        return loss
    if basis in ("nH_squared", "ne_nH"):
        loss = loss * densities["nH"] * densities["nH" if basis == "nH_squared" else "ne"]
    return loss / rho


@PropertyBase.dataclass
class GasSpecies(PropertyBase[dict[str, SimArray]]):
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
    >>> cells["loss"] = SimArray([2., -2.], "erg g^-1 s^-1")
    >>> cells["energy"] = SimArray([8., 8.], "erg g^-1")
    >>> model = GasSpecies(0.7, cooling_field="loss", cooling_basis="specific",
    ...                    positive="cooling", thermal_field="energy")
    >>> times = model(cells)["cooling_time"].in_units("s")
    >>> assert np.isclose(times[0], 4.) and np.isnan(times[1])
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
        x = self.hydrogen_fraction
        if isinstance(x, tuple) and len(x) == 2:
            _check_name(x[0])
            check_integer(x[1], "element column", minimum=0)
        elif isinstance(x, str):
            _check_name(x)
        elif isinstance(x, bool) or not isinstance(x, (float, int, np.integer, np.floating)) or not 0 <= x <= 1:
            raise ValueError("Use a mass fraction in [0,1], field name or (table, column).")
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
        if self.cooling_basis == "ne_nH" and not self._provides("ne"):
            raise ValueError("ne_nH requires an electron input.")

    def _provides(self, name: str) -> bool:
        if name in _HYDROGEN:
            return getattr(self, _HYDROGEN[name]) is not None
        if name == "ne":
            return self.electron_abundance is not None or self.electron_mass_fraction is not None
        if name in ("cooling_rate", "heating_rate"):
            return self.cooling_field is not None
        if name == "cooling_time":
            return self.thermal_field is not None
        return name == "nH"

    def field(self, name: str) -> "GasSpeciesField":
        """Pass one quantity through the calculator graph without changing the snapshot."""
        return GasSpeciesField(name, source=self)

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, SimArray]:
        """Derive physical species number densities and requested cooling quantities in gas particle order."""
        gas = sim.gas
        if not len(gas):
            return {k: SimArray([], u) for k, u in _OUTPUT_UNITS.items() if self._provides(k)}
        raw = _physical_field(gas, params.density_field, params.density_units)
        rho = gas_scalar(gas, raw, "g cm^-3", positive=True, role=params.density_field)
        x = _hydrogen(gas, params.hydrogen_fraction)
        if np.any(x > 1):
            raise ValueError("Hydrogen mass fraction exceeds unity.")
        densities = {"nH": x * rho / _MP}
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
            densities[output] = nuclei * fraction / (2 if output == "nH2" else 1)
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
            result["cooling_rate"] = SimArray(loss, _SPECIFIC)
            result["heating_rate"] = SimArray(np.maximum(-loss, 0), _SPECIFIC)
            if params.thermal_field is not None:
                thermal = _physical_field(gas, params.thermal_field, params.thermal_units)
                energy = gas_scalar(gas, thermal, "erg g^-1", role=params.thermal_field)
                time = np.divide(energy, loss, out=np.full(len(gas), np.nan), where=loss > 0)
                result["cooling_time"] = SimArray(time, "s").in_units("Gyr")
        return result


@PostprocessorBase.dataclass
class GasSpeciesField(PostprocessorBase[SimArray]):
    """Select one physical quantity from a GasSpecies result.

    Parameters
    ----------
    name : str
        Requested output key, e.g. nH or ne.
    source : GasSpecies, keyword-only
        Calculator configured to provide that output.

    Returns
    -------
    SimArray
        ``.run(sim).value`` returns one value per gas element in the unit of the
        chosen species or cooling output.

    See Also
    --------
    GasSpecies : Specify the upstream chemical model.

    Notes
    -----
    Index the upstream mapping without changing units or row order.
    The source must provide the requested key. For consumers such as
    CGMProfile, apply any selection to the consumer or enclosing Pipeline
    so density and temperature rows stay aligned.

    Examples
    --------
    For gas of positive physical density, obtain hydrogen nuclei per cubic centimetre.

    >>> from pynbodyext.properties import GasSpeciesField
    >>> import numpy as np
    >>> from pynbodyext.properties import GasSpecies
    >>> number = GasSpeciesField("nH", source=GasSpecies(0.7))(gas)
    >>> assert np.all(number.in_units("cm^-3") > 0)
    """

    signature_name = "pynbodyext.properties.GasSpeciesField"

    name: str

    def __post_init__(self) -> None:
        _check_name(self.name)
        if not isinstance(self.source, GasSpecies) or not self.source._provides(self.name):
            raise ValueError(f"GasSpecies does not provide {self.name!r}.")

    def process(self, value: Any) -> SimArray:
        """Extract the named physical field from a gas species measurement."""
        return value[self.name]


def check_gas_input(field: Any, role: str) -> None:
    """Accept a field name or a matching calculator on the same gas selection."""
    if not isinstance(field, GasSpeciesField):
        _check_name(field)
        return
    if not isinstance(field.source, GasSpecies):
        raise ValueError("Expected a GasSpecies source.")
    if any(calc.scope.transforms or calc.scope.filter is not None for calc in (field, field.source)):
        raise ValueError("Apply the gas selection to the consumer or its pipeline.")
    if field.name != role and not (role == "number" and field.name in ("ne", "nH", *_HYDROGEN)):
        raise ValueError(f"Expected {role}, received {field.name}.")
