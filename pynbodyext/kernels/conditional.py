"""Normalize additive cell arrays and compute directional cumulative means."""

from typing import Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.util.arrays import scalar_in_units


def _divide(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.divide(a, b, out=np.full_like(a, np.nan, dtype=float), where=b > 0)


def normalize_cells(
    w: np.ndarray, wunit: Any, i: int, edge: np.ndarray, unit: Any, *,
    per_dex: bool, threshold: Any, num: np.ndarray | None, nunit: Any
) -> dict[str, Any]:
    """Return fractions and density per unit interval or per dex."""
    widths = np.diff(np.log10(edge) if per_dex else edge)
    shape = [1] * w.ndim
    shape[i] = len(widths)
    total = w.sum(axis=i, keepdims=True)
    fraction = _divide(w, total)
    result: dict[str, Any] = {
        "axis": i,
        "edges": SimArray(edge.copy(), unit),
        "per_dex": per_dex,
        "total": SimArray(total.squeeze(i), wunit),
        "fraction": SimArray(fraction, "1"),
        "density": SimArray(fraction / widths.reshape(shape), units.Unit("1") if per_dex else unit**-1),
    }
    for name, step in (("forward", 1), ("reverse", -1)):
        view = (slice(None),) * i + (slice(None, None, step),)
        summed = w[view].cumsum(axis=i)[view]
        result[name + "_sum"] = SimArray(summed, wunit)
        result[name] = SimArray(_divide(summed, total), "1")
        if num is not None:
            accumulated = num[view].cumsum(axis=i)[view]
            result[name + "_numerator"] = SimArray(accumulated, nunit)
            result[name + "_mean"] = SimArray(_divide(accumulated, summed), nunit / wunit)
    if threshold is not None:
        cut = scalar_in_units(threshold, unit, "threshold")
        match = np.flatnonzero(np.isclose(edge, cut, rtol=1e-12, atol=0))
        if len(match) != 1:
            raise ValueError("Threshold must coincide with one unique bin edge.")
        start = int(match[0])
        result["threshold"] = SimArray(edge[start], unit)
        above = np.take(w, np.arange(start, len(widths)), axis=i).sum(axis=i)
        result["above_fraction"] = SimArray(_divide(above, total.squeeze(i)), "1")
    return result
