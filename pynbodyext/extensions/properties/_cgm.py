"""Gas phase budgets and thermodynamics in concentric spherical shells."""

from typing import Any

from pynbodyext.calculate.runtime.runtime import CalcRuntime
from pynbodyext.extensions._shared.contracts import is_measurement
from pynbodyext.extensions._shared.species import check_gas_input
from pynbodyext.extensions.properties._gas import resolve_shell_params


def _check_cooling_inputs(time: Any, rate: Any) -> None:
    if time is not None and rate is not None:
        raise ValueError("Specify only one of cooling_time_field and cooling_rate_field.")
    if time is not None:
        check_gas_input(time, "cooling_time")
    if rate is not None:
        check_gas_input(rate, "cooling_rate")


def resolve_cooling_params(runtime: CalcRuntime, values: dict[str, Any], rate: Any) -> dict[str, Any]:
    """Keep the source's exclusions when a profile derives time with its own energy."""
    values = resolve_shell_params(runtime, values)
    if is_measurement(rate, "GasSpeciesField") and is_measurement(rate.source, "IonizationEquilibrium"):
        source = rate.source
        if source.eos_temperature is not None or source.bounds == "nan":
            output = runtime.public_value(source)
            exclude = output["eos_replaced"]
            if source.bounds == "nan":
                exclude = exclude | ~output["valid"]
            if exclude.any():
                # Only positive losses enter a time average. Apply the mask
                # to a local copy, leaving the reusable physical rate intact.
                loss = values["cooling_rate_field"].copy()
                loss[exclude] = 0
                values["cooling_rate_field"] = loss
    return values
