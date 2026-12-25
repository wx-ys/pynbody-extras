"""Gas phase budgets and thermodynamics in concentric spherical shells."""

from typing import Any

from pynbodyext.extensions._shared.species import check_gas_input


def _check_cooling_inputs(time: Any, rate: Any) -> None:
    if time is not None and rate is not None:
        raise ValueError("Specify only one of cooling_time_field and cooling_rate_field.")
    if time is not None:
        check_gas_input(time, "cooling_time")
    if rate is not None:
        check_gas_input(rate, "cooling_rate")
