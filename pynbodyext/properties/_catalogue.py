"""Columns, row selection and stable bin groups for catalogue measurements.

Keep this module independent of the measurements that consume the columns.
"""

from collections.abc import Hashable, Iterable
from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.calculate import BinAxis
from pynbodyext.util.arrays import increasing_edges


def _unit(x: Any) -> Any:
    return x.units if units.has_units(x) else None


def _with_unit(values: np.ndarray, unit: Any) -> np.ndarray:
    return SimArray(values, unit) if unit is not None else values


def _check_dimension(array: Any, expected: str, name: str) -> None:
    # Check the dimension only. Preserve any common cosmological factors.
    if units.has_units(array):
        try:
            array.units.ratio(expected, a=1, h=1)
        except units.UnitsException as exc:
            raise ValueError(f"Incompatible {name} units.") from exc


def _number(value: Any, unit: Any, name: str, *, column: Any = None) -> float:
    """Bare numbers use the selected unit. Convert quantities before comparing."""
    try:
        if isinstance(value, str):
            value = units.Unit(value)
        if units.has_units(value) or units.is_unit(value):
            if unit is None:
                raise ValueError(f"{name} has units but the column is unitless.")
            context = column.conversion_context() if hasattr(column, "conversion_context") else {}
            value = value.in_units(unit, **context)
    except (units.UnitsException, KeyError) as exc:
        raise ValueError(f"Incompatible {name} units.") from exc
    raw = np.asarray(value)
    if raw.shape or raw.dtype.kind not in "iuf" or not np.isfinite(raw):
        raise ValueError(f"{name} must be a finite real scalar.")
    return float(raw)


def _column_number(value: Any, column: Any, name: str) -> float:
    """Convert a cut to the column frame while its a and h are available."""
    if np.ma.is_masked(value):
        raise ValueError(f"{name} requires an unmasked value.")
    return _number(value, _unit(column), name, column=column)


def _array(x: Any, name: str, target: Any = None, *, vector: bool = True) -> np.ndarray:
    """Read real values, mapping masked entries to NaN.

    A plain float column may share memory with the input. Copy before
    writing or returning its contents as an independent result.
    """
    raw = np.asarray(x)
    if raw.dtype.kind not in "iuf" or (vector and raw.ndim != 1):
        expected = "a real, one-dimensional column" if vector else "a real array"
        raise ValueError(f"{name} must be {expected}.")
    values = np.asarray(raw, dtype=float)
    if np.ma.isMaskedArray(x):
        values = np.where(np.ma.getmaskarray(x), np.nan, values)
    if target is not None and units.has_units(x):
        try:
            factor = x.units.ratio(target, **(x.conversion_context() if hasattr(x, "conversion_context") else {}))
        except (units.UnitsException, KeyError) as exc:
            raise ValueError(f"Incompatible units for {name}.") from exc
        values = values * factor
    return values


def _missing(value: Any) -> bool:
    return (
        value is None or value is np.ma.masked or (isinstance(value, (float, np.floating)) and not np.isfinite(value))
    )


def _identities(ids: Iterable[Hashable] | None, size: int) -> tuple[Hashable, ...]:
    # A numpy cast can coerce heterogeneous IDs to strings or round large integers.
    if ids is None:
        return tuple(range(size))
    keys = tuple(ids)
    if len(keys) != size or any(_missing(key) or not isinstance(key, Hashable) for key in keys):
        raise ValueError("Expected one non-missing, hashable ID per row.")
    if len(set(keys)) != size:
        raise ValueError("Catalogue IDs must be unique.")
    return keys


def _rows(selection: ArrayLike | None, size: int, name: str) -> np.ndarray:
    if selection is None:
        return np.arange(size, dtype=np.intp)
    values = np.asarray(selection)
    if values.ndim != 1 or np.ma.is_masked(selection):
        raise ValueError(f"{name} requires unmasked one-dimensional indices or a boolean mask.")
    if values.dtype.kind == "b":
        if len(values) != size:
            raise ValueError(f"{name} mask must match the catalogue length.")
        return np.flatnonzero(values)
    if values.size and (values.dtype.kind not in "iu" or np.any(values < 0) or np.any(values >= size)):
        raise ValueError(f"{name} indices must be integers in the catalogue range.")
    if len(np.unique(values)) != len(values):
        raise ValueError(f"{name} cannot contain duplicate rows.")
    return values.astype(np.intp, copy=False)


def _edges(values: ArrayLike, name: str, unit: Any) -> np.ndarray:
    return increasing_edges(_array(values, name, unit), name)


def _axis(edges: ArrayLike, unit: Any = "1") -> tuple[np.ndarray, BinAxis]:
    bounds = _edges(edges, "edges", unit).copy()
    if len(bounds) < 2:
        raise ValueError("Provide at least two bin edges.")
    return bounds, BinAxis("sample", "sample", bounds[:-1], bounds[1:], include_rightmost=True)


def _levels(percentiles: Iterable[float]) -> tuple[float, ...]:
    levels = tuple(_number(p, None, "percentile") for p in percentiles)
    if not levels or not all(0 <= p <= 100 for p in levels):
        raise ValueError("Provide percentiles in [0, 100].")
    return levels


def _group_rows(index: np.ndarray, size: int) -> tuple[np.ndarray, list[np.ndarray]]:
    """Return counts and original rows per bin, skipping BinAxis's -1 sentinel."""
    rows = np.flatnonzero(index >= 0)
    labels = index[rows]
    counts = np.bincount(labels, minlength=size)
    ordered = rows[np.argsort(labels, kind="stable")]
    return counts, np.split(ordered, counts.cumsum()[:-1])
