"""Validate physical quantities, column shapes and catalogue row selections."""

from collections.abc import Hashable, Iterable
from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.util.arrays import array_unit_source, increasing_edges, scalar_in_units


def _metadata(column: Any) -> Any:
    # Only value extraction needs to scan an entire Python sequence.
    return array_unit_source(column) if np.ma.isMaskedArray(column) else column


def column_unit(x: Any) -> Any:
    """Return a physical column's unit, including beneath a mask."""
    source = _metadata(x)
    return source.units if units.has_units(source) else None


def with_unit(values: np.ndarray, unit: Any, *, source: Any = None) -> np.ndarray:
    """Keep a source column's live conversion context when returning derived values."""
    if unit is None:
        return values
    return SimArray(values, unit, sim=getattr(_metadata(source), "sim", None))


def check_dimension(array: Any, expected: str, name: str) -> None:
    """Check dimensions without evaluating shared cosmological factors."""
    unit = column_unit(array)
    if unit is not None:
        try:
            unit.ratio(expected, a=1, h=1)
        except units.UnitsException as exc:
            raise ValueError(f"Incompatible {name} units.") from exc


def quantity_value(value: Any, unit: Any, name: str, *, column: Any = None) -> float:
    """Bare numbers use the selected unit. Convert quantities before comparing."""
    column = _metadata(column)
    context = column.conversion_context() if hasattr(column, "conversion_context") else {}
    try:
        return scalar_in_units(value, unit, name, **context)
    except (units.UnitsException, KeyError) as exc:
        raise ValueError(f"Incompatible {name} units.") from exc


def cut_in_column(value: Any, column: Any, name: str) -> float:
    """Convert a cut to the column frame while its a and h are available."""
    return quantity_value(value, column_unit(column), name, column=column)


def column_values(x: Any, name: str, target: Any = None, *, vector: bool = True) -> np.ndarray:
    """Read real values, mapping masked entries to NaN.

    A plain float column may share memory with the input. Copy before
    writing or returning its contents as an independent result.
    """
    source = array_unit_source(x)
    raw = np.asarray(source)
    if raw.dtype.kind not in "iuf" or (vector and raw.ndim != 1):
        expected = "a real, one-dimensional column" if vector else "a real array"
        raise ValueError(f"{name} must be {expected}.")
    values = np.asarray(raw, dtype=float)
    if np.ma.isMaskedArray(x):
        values = np.where(np.ma.getmaskarray(x), np.nan, values)
    if target is not None and units.has_units(source):
        try:
            factor = source.units.ratio(
                target, **(source.conversion_context() if hasattr(source, "conversion_context") else {})
            )
        except (units.UnitsException, KeyError) as exc:
            raise ValueError(f"Incompatible units for {name}.") from exc
        values = values * factor
    return values


def values_in_column(values: ArrayLike, column: ArrayLike, name: str) -> np.ndarray:
    """Convert edges or coordinates in the primary column's frame, preserving masks as NaN."""
    unit = column_unit(values)
    scale = 1.0 if unit is None else cut_in_column(unit, column, name)
    raw = column_values(values, name, vector=False)
    return raw if scale == 1 else raw * scale


def is_missing(value: Any) -> bool:
    """Identify a missing catalogue key or exact-match label."""
    return (
        value is None or value is np.ma.masked or (isinstance(value, (float, np.floating)) and not np.isfinite(value))
    )


def catalogue_ids(ids: Iterable[Hashable] | None, size: int) -> tuple[Hashable, ...]:
    """Keep heterogeneous unique keys exact, defaulting to input row numbers."""
    if ids is None:
        return tuple(range(size))
    keys = tuple(ids)
    if len(keys) != size or any(is_missing(key) or not isinstance(key, Hashable) for key in keys):
        raise ValueError("Expected one non-missing, hashable ID per row.")
    if len(set(keys)) != size:
        raise ValueError("Catalogue IDs must be unique.")
    return keys


def selected_rows(selection: ArrayLike | None, size: int, name: str) -> np.ndarray:
    """Return unique rows in selection order from a mask or exact indices."""
    if selection is None:
        return np.arange(size, dtype=np.intp)
    values = np.asarray(selection)
    if (
        isinstance(selection, (tuple, list))
        and values.dtype.kind != "b"
        and any(isinstance(x, (bool, np.bool_)) for x in selection)
    ):
        raise ValueError(f"{name} cannot mix mask entries and row indices.")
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


def edge_values(values: ArrayLike, name: str, unit: Any) -> np.ndarray:
    """Require finite, strictly increasing coordinates in the given unit."""
    return increasing_edges(column_values(values, name, unit), name)


def bin_bounds(edges: ArrayLike, unit: Any) -> np.ndarray:
    """Return detached boundaries defining at least one interval."""
    bounds = edge_values(edges, "edges", unit).copy()
    if len(bounds) < 2:
        raise ValueError("Provide at least two bin edges.")
    return bounds


def percentile_levels(percentiles: Iterable[float]) -> tuple[float, ...]:
    """Read a nonempty sequence of percentiles in the closed range [0, 100]."""
    levels = tuple(quantity_value(p, None, "percentile") for p in percentiles)
    if not levels or not all(0 <= p <= 100 for p in levels):
        raise ValueError("Provide percentiles in [0, 100].")
    return levels
