"""Explicit composition and net energy source conventions for gas particles."""

from typing import Any

from pynbodyext.extensions._shared.contracts import is_measurement
from pynbodyext.util._particle_fields import check_field_names as _check_name

_HYDROGEN = {"nHI": "hi_fraction", "nHII": "hii_fraction", "nH2": "h2_fraction"}


def provides(source: Any, name: str) -> bool:
    if is_measurement(source, "IonizationEquilibrium") or is_measurement(source, "HydrogenPartition"):
        return name in source._output_units()
    return is_measurement(source, "GasSpecies") and _stored_field(source, name)


def _stored_field(source: Any, name: str) -> bool:
    if name in _HYDROGEN:
        return getattr(source, _HYDROGEN[name]) is not None
    if name == "ne":
        return source.electron_abundance is not None or source.electron_mass_fraction is not None
    if name in ("cooling_rate", "heating_rate"):
        return source.cooling_field is not None
    if name == "cooling_time":
        return source.thermal_field is not None
    return name == "nH"


def require_aligned(*calculators: Any) -> None:
    if any(calc.scope.transforms or calc.scope.filter is not None for calc in calculators):
        raise ValueError("Apply the gas selection to the consumer or its pipeline.")


def check_gas_input(field: Any, role: str) -> None:
    """Accept a field name or a matching calculator on the same gas selection."""
    if not is_measurement(field, "GasSpeciesField"):
        _check_name(field)
        return
    require_aligned(field, field.source)
    name = field.name
    if role == "number" and name.startswith("n"):
        return
    if role == "mass" and name.startswith("m"):
        return
    if role == "ion_fraction" and name.startswith("f") and name not in ("fH2", "fNeutral"):
        return
    if role == "gas_fraction" and name.startswith("X"):
        return
    if name != role:
        raise ValueError(f"Expected {role}, received {field.name}.")
