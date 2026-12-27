"""Shared gas composition, cooling conversion and field selection for particle measurements."""

from typing import TYPE_CHECKING, Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap

from pynbodyext._assembly import builtin_calculator
from pynbodyext.extensions._shared.species import _check_name
from pynbodyext.kernels.thermochemistry import PROTON as _MP
from pynbodyext.util._integers import check_integer
from pynbodyext.util._particle_fields import gas_scalar

if TYPE_CHECKING:
    from pynbodyext.extensions.postprocessors.species import GasSpeciesField
else:
    from typing import ForwardRef

    # Runtime introspection can resolve the return type without loading the
    # reduction provider on first import of the particle calculator.
    GasSpeciesField = ForwardRef('builtin_calculator("pynbodyext.properties.GasSpeciesField")')

_SPECIFIC = "erg g^-1 s^-1"
# Independently stored components can round in opposite directions.
# Apply the tolerance relative to the available reservoir, even for trace amounts.
_BUDGET_LIMIT = 1.0 + 4 * float(np.finfo(np.float32).eps)


def _check_fraction_source(x: Any) -> None:
    if isinstance(x, tuple) and len(x) == 2:
        _check_name(x[0])
        check_integer(x[1], "element column", minimum=0)
    elif isinstance(x, str):
        _check_name(x)
    elif isinstance(x, bool) or not isinstance(x, (float, int, np.integer, np.floating)) or not 0 <= x <= 1:
        raise ValueError("Use a mass fraction in [0,1], field name or (table, column).")


def _mass_fraction(sim: SimSnap, source: Any, element: str) -> np.ndarray:
    if isinstance(source, tuple):
        field, i = source
        with sim.lazy_derive_off:
            table = sim[field]
        if table.ndim != 2 or table.shape[1] <= i:
            raise ValueError(f"Expected an element table with column {i} in {field}.")
        values = gas_scalar(sim, table[:, i], "1", role=field)
    elif isinstance(source, str):
        values = gas_scalar(sim, source, "1")
    else:
        values = np.full(len(sim), source, dtype=float)
    if np.any(values > 1):
        raise ValueError(f"{element} mass fraction exceeds unity.")
    return values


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


def _composition(gas: SimSnap, params: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    raw = _physical_field(gas, params.density_field, params.density_units)
    rho = gas_scalar(gas, raw, "g cm^-3", positive=True, role=params.density_field)
    x = _mass_fraction(gas, params.hydrogen_fraction, "Hydrogen")
    return rho, x, x * rho / _MP


def _hydrogen_density(name: str, nuclei: np.ndarray, fraction: np.ndarray) -> np.ndarray:
    """A molecular number counts two hydrogen nuclei."""
    return nuclei * fraction / (2 if name == "nH2" else 1)


def _specific_rate(loss: np.ndarray, basis: str, rho: np.ndarray, densities: dict[str, np.ndarray]) -> np.ndarray:
    if basis == "specific":
        return loss
    if basis in ("nH_squared", "ne_nH"):
        loss = loss * densities["nH"] * densities["nH" if basis == "nH_squared" else "ne"]
    return loss / rho


def _net_rates(gas: SimSnap, params: Any, loss: np.ndarray, energy: np.ndarray | None = None) -> dict[str, SimArray]:
    result = {"cooling_rate": SimArray(loss, _SPECIFIC), "heating_rate": SimArray(np.maximum(-loss, 0), _SPECIFIC)}
    if params.thermal_field is not None:
        if energy is None:
            thermal = _physical_field(gas, params.thermal_field, params.thermal_units)
            energy = gas_scalar(gas, thermal, "erg g^-1", role=params.thermal_field)
        time = np.divide(energy, loss, out=np.full(len(gas), np.nan), where=loss > 0)
        result["cooling_time"] = SimArray(time, "s").in_units("Gyr")
    return result


class _SpeciesFields:
    """Use a single registered selector for all supported gas measurements."""

    def field(self, name: str) -> "GasSpeciesField":
        """Pass one quantity through the calculator graph without changing the snapshot."""
        return builtin_calculator("pynbodyext.properties.GasSpeciesField")(name, source=self)
