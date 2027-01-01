"""Preserve unit-bearing sequences and resolve dynamic scalar parameters."""

from typing import Any, Literal

import numpy as np
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.calculate.params import RuntimeValueResolver, resolve_value_for
from pynbodyext.calculate.params.fields import record_init_value
from pynbodyext.calculate.result.signature import DEFAULT_INLINE_ARRAY_BYTES
from pynbodyext.calculate.runtime.runtime import CalcRuntime
from pynbodyext.util.arrays import boundary_values


def freeze_axis(
    calculator: Any, name: str, *, preserve_inline: bool = False, preserve_unit_dtype: bool = False
) -> None:
    """Keep numeric axis values replayable even for long NumPy arrays.

    Large arrays normally contribute only a digest to the recipe. Preserve
    each boundary and its units so cosmological factors still resolve in
    the context of the input snapshot. Preserve the historical representation
    of short arrays for calculators that accepted them directly. Sequences
    retain calculator dependencies, and a list keeps its original recipe key.

    Use preserve_unit_dtype when replacing direct array conversion. Promoting
    each boundary before converting units can move particles between shells.
    Existing providers that signed float64 scalars keep those keys by default.
    """
    values = boundary_values(getattr(calculator, name), name)
    if isinstance(values, (list, tuple)):
        items = tuple(item.copy() if isinstance(item, np.ndarray) else item for item in values)
        setattr(calculator, name, items)
        record_init_value(calculator, name, list(items) if isinstance(values, list) else items)
        return
    if not isinstance(values, np.ndarray) or values.ndim != 1 or values.dtype.kind not in "iuf":
        return
    edges: np.ndarray | tuple[Any, ...]
    if preserve_inline and values.nbytes <= DEFAULT_INLINE_ARRAY_BYTES:
        edges = values.copy()
        edges.flags.writeable = False
    elif isinstance(values, SimArray) and units.has_unit(values):
        # Scalar indexing drops the unit owner. Take zero-dimensional views
        # of a private copy so long axes retain the same epoch as short ones.
        axis = values.copy() if preserve_unit_dtype else values.astype(float, copy=True)
        axis.flags.writeable = False
        edges = tuple(axis[i : i + 1].reshape(()) for i in range(len(axis)))
    else:
        edges = tuple(map(float, values))
    setattr(calculator, name, edges)
    record_init_value(calculator, name, edges)


def resolve_sequence(
    runtime: CalcRuntime,
    values: dict[str, Any],
    name: str,
    unit: Any,
    *,
    deferred: Literal["native", "float64"] | None = None,
) -> None:
    """Convert deferred coordinates once, in the same precision as the axis they delimit."""
    raw = values[name]
    sequence = isinstance(raw, (list, tuple))
    if raw is None or not (sequence or deferred or np.ma.isMaskedArray(raw)):
        return
    resolver = RuntimeValueResolver(runtime.ctx, runtime.input, ("init", name))

    def convert(value: Any) -> Any:
        # Check a dynamic scalar's mask before the unit resolver extracts .item().
        value = boundary_values(value, name)
        if deferred and isinstance(value, SimArray) and value.dtype.kind in "iuf":
            if deferred == "float64":
                value = value.astype(float, copy=False)
            if units.has_unit(value) and value.units == unit and not value.conversion_context():
                # A composite unit divided by itself can round just below 1.
                return value.item() if value.size == 1 else value
        result = resolve_value_for(resolver, value, target_units=unit)
        if deferred == "native" and units.has_unit(value) and value.dtype.kind == "f":
            # A frozen axis can be one vector or a tuple of scalar quantities.
            # Its declared precision must give the same membership in either form.
            return np.asarray(result, dtype=value.dtype)
        return result

    if sequence:
        values[name] = [convert(resolve_value_for(resolver, edge) if callable(edge) else edge) for edge in raw]
    else:
        values[name] = convert(raw)
