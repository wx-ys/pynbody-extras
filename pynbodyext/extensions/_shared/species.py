"""Explicit composition and net energy source conventions for gas particles."""

from typing import Any

from pynbodyext.extensions._shared.contracts import is_measurement

_HYDROGEN = {"nHI": "hi_fraction", "nHII": "hii_fraction", "nH2": "h2_fraction"}


def _check_name(name: Any) -> None:
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Supply a nonempty gas field name.")


def provides(source: Any, name: str) -> bool:
    if name in _HYDROGEN:
        return getattr(source, _HYDROGEN[name]) is not None
    if name == "ne":
        return source.electron_abundance is not None or source.electron_mass_fraction is not None
    if name in ("cooling_rate", "heating_rate"):
        return source.cooling_field is not None
    if name == "cooling_time":
        return source.thermal_field is not None
    return name == "nH"


def check_gas_input(field: Any, role: str) -> None:
    """Accept a field name or a matching calculator on the same gas selection."""
    if not is_measurement(field, "GasSpeciesField"):
        _check_name(field)
        return
    if not is_measurement(field.source, "GasSpecies"):
        raise ValueError("Expected a GasSpecies source.")
    if any(calc.scope.transforms or calc.scope.filter is not None for calc in (field, field.source)):
        raise ValueError("Apply the gas selection to the consumer or its pipeline.")
    if field.name != role and not (role == "number" and field.name in ("ne", "nH", *_HYDROGEN)):
        raise ValueError(f"Expected {role}, received {field.name}.")
