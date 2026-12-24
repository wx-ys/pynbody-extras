"""Project scientific scalars for both sample tables and detached study results."""

from __future__ import annotations

from typing import Any

import numpy as np
from pynbody import units as pynbody_units

from pynbodyext.util.arrays import array_unit_source, unit_label_for_storage


def project_column(values: list[Any], label: str, target: str | None = None) -> tuple[list[Any], str | None]:
    """Check units before scalar extraction and separate masked samples from stored values."""
    labels: set[str | None] = set()
    projected: list[Any] = []
    for value in values:
        if value is None:
            projected.append(None)
            continue
        source = array_unit_source(value) if np.ma.isMaskedArray(value) else value
        unit = unit_label_for_storage(getattr(source, "units", None))
        masked = np.ma.isMaskedArray(value) and value.size == 1 and np.ma.is_masked(value)
        if not masked or unit is not None:
            labels.add(unit)
        converted = None if masked else value
        if target is not None and unit is not None:
            if np.size(value) != 1 or np.asarray(source).dtype.kind not in "biufc":
                raise ValueError(f"column {label!r} requires scalar values for unit conversion")
            try:
                context = source.conversion_context() if hasattr(source, "conversion_context") else {}
                ratio = pynbody_units.Unit(unit).ratio(target, **context)
            except pynbody_units.UnitsException as exc:
                raise ValueError(f"incompatible units for column {label!r}: {target}") from exc
            if not masked:
                # Extract first so float32 masses can expand to SI units without overflowing.
                converted = np.asarray(source).item() * ratio
        projected.append(converted)
    if None in labels and (target is not None or len(labels) > 1):
        raise ValueError(f"cannot convert or combine unitless values in column {label!r} with unit-bearing values")
    if target is None and len(labels) > 1:
        raise ValueError(f"mixed units in {label!r} require an explicit target unit")
    return projected, target if target is not None else next(iter(labels), None)
