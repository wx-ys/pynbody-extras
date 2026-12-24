"""Preserve unit-bearing axis inputs and resolve per-edge calculator parameters."""

from typing import Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.calculate import CalcRuntime
from pynbodyext.calculate.params import RuntimeValueResolver, resolve_value_for
from pynbodyext.calculate.params.fields import record_init_value


def freeze_axis(calculator: Any, name: str) -> None:
    """Keep numeric axis values replayable even for long NumPy arrays.

    Large arrays normally contribute only a digest to the recipe. Preserve
    each boundary and its units so cosmological factors still resolve in
    the context of the input snapshot.
    """
    values = getattr(calculator, name)
    if not isinstance(values, np.ndarray) or values.ndim != 1 or values.dtype.kind not in "iuf":
        return
    edges = tuple(map(float, values))
    if isinstance(values, SimArray) and units.has_unit(values):
        edges = tuple(SimArray(x, values.units) for x in edges)
    setattr(calculator, name, edges)
    record_init_value(calculator, name, edges)


def _resolve_sequence(runtime: CalcRuntime, values: dict[str, Any], name: str, unit: Any) -> None:
    if isinstance(values[name], (list, tuple)):
        resolver = RuntimeValueResolver(runtime.ctx, runtime.input, ("init", name))
        values[name] = [resolve_value_for(resolver, edge, target_units=unit) for edge in values[name]]
