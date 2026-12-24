"""Preserve unit-bearing axis inputs and resolve per-edge calculator parameters."""

from typing import Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.calculate import BinAxis, CalcRuntime
from pynbodyext.calculate.params import RuntimeValueResolver, resolve_value_for
from pynbodyext.calculate.params.fields import record_init_value
from pynbodyext.calculate.result.signature import DEFAULT_INLINE_ARRAY_BYTES
from pynbodyext.util.arrays import _boundary_values, increasing_edges


def freeze_axis(calculator: Any, name: str, *, preserve_inline: bool = False) -> None:
    """Keep numeric axis values replayable even for long NumPy arrays.

    Large arrays normally contribute only a digest to the recipe. Preserve
    each boundary and its units so cosmological factors still resolve in
    the context of the input snapshot. Preserve the historical representation
    of short arrays for calculators that accepted them directly. Sequences
    retain calculator dependencies, and a list keeps its original recipe key.
    """
    values = _boundary_values(getattr(calculator, name), name)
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
    else:
        edges = tuple(map(float, values))
        if isinstance(values, SimArray) and units.has_unit(values):
            edges = tuple(SimArray(x, values.units) for x in edges)
    setattr(calculator, name, edges)
    record_init_value(calculator, name, edges)


def stellar_axis(name: str, values: Any) -> BinAxis:
    """Use nonnegative stellar time or radius intervals including the final edge."""
    edges = increasing_edges(values, name)
    if len(edges) < 2 or edges[0] < 0:
        raise ValueError(f"{name} requires at least two nonnegative edges.")
    return BinAxis(name, name, edges[:-1], edges[1:], include_rightmost=True)


def _resolve_sequence(runtime: CalcRuntime, values: dict[str, Any], name: str, unit: Any) -> None:
    raw = values[name]
    if np.ma.isMaskedArray(raw):
        resolver = RuntimeValueResolver(runtime.ctx, runtime.input, ("init", name))
        values[name] = resolve_value_for(resolver, _boundary_values(raw, name), target_units=unit)
    elif isinstance(raw, (list, tuple)):
        resolver = RuntimeValueResolver(runtime.ctx, runtime.input, ("init", name))
        resolved = []
        for edge in raw:
            # Check a dynamic scalar's mask before the unit resolver extracts .item().
            value = resolve_value_for(resolver, edge) if callable(edge) else edge
            resolved.append(resolve_value_for(resolver, _boundary_values(value, name), target_units=unit))
        values[name] = resolved
