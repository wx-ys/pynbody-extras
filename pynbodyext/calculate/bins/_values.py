"""Shared scalar units and array validation for measured grid products."""

from typing import Any

import numpy as np
from pynbody import units


def _unit(data: Any) -> Any:
    return data.units if units.has_unit(data) else units.Unit("1")


def _unit_bases(unit: Any) -> str:
    # Strip the formatted scale directly. Dividing the unit by its scale
    # can leave a residual 0.999... which formats as a second scale token.
    text = str(unit)
    return text if float(unit) == 1 else text.partition(" ")[2]


def _unit_text(unit: Any) -> str:
    # Pynbody rounds non-unit scale factors when formatting a composite.
    scale = float(unit)
    if unit.is_dimensionless():
        return f"{unit.ratio('1'):.17g}"
    return str(unit) if scale == 1 else f"{scale:.17g} {_unit_bases(unit)}"


def _reject_masked(data: Any) -> None:
    if np.ma.isMaskedArray(data):
        raise ValueError("Fill or remove masked values explicitly before processing the grid.")


def _array(values: Any) -> np.ndarray:
    _reject_masked(values)
    data = np.asarray(values)
    if data.dtype.kind not in "iuf":
        raise ValueError("Supply real numeric values.")
    return data


def linear_fit(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Fit an unweighted line to finite pairs, centering before forming products."""
    if len(x) < 2:
        return np.nan, np.nan
    dx = x - x.mean()
    ss = dx @ dx
    if ss <= 0:
        return np.nan, np.nan
    slope = float((dx @ (y - y.mean())) / ss)
    return slope, float(y.mean() - slope * x.mean())
