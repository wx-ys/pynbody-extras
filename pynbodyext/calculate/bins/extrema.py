"""Common-member extrema on live grids, including unsigned particle IDs."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from typing import TYPE_CHECKING, Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.util.arrays import _id_array

from ._deposition import _read
from ._values import _array, _reject_masked, _unit
from .arrays import BinsArray  # noqa: TC001 - public ExtremaQueries annotations
from .extensions import BinQuery, derived

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from pynbody.snapshot import SimSnap

    from .result import BinNDResult


_Winners = tuple[np.ndarray, np.ndarray, np.ndarray]


def _integer_column(values: Any, name: str) -> np.ndarray:
    ids = _id_array(values, name)
    if ids.dtype.kind == "O":
        # Python lists can mix small and unsigned 64-bit IDs, which
        # np.asarray would otherwise promote to floating point.
        dtype = np.uint64 if len(ids) and min(ids) >= 0 else np.int64
        try:
            return ids.astype(dtype)
        except OverflowError as exc:
            raise ValueError(f"{name} must fit one 64-bit integer type.") from exc
    return ids


def _winning_rows(values: np.ndarray, keys: np.ndarray, rows: np.ndarray, slot: np.ndarray, mode: str) -> _Winners:
    n = len(values)
    valid = np.isfinite(values[rows])
    rows, slot = rows[valid], slot[valid]
    # Initialize occupied slots from a member, avoiding float sentinels
    # that would round large integer values. Resolve ties by input order.
    best = np.empty(keys.size, dtype=values.dtype)
    best[slot] = values[rows]
    operation = np.maximum if mode == "max" else np.minimum
    operation.at(best, slot, values[rows])
    chosen = best[slot] == values[rows]
    index = np.full(keys.size, n, dtype=np.intp)
    np.minimum.at(index, slot[chosen], rows[chosen])
    index[index == n] = -1
    ties = np.bincount(slot[chosen], minlength=keys.size)
    return keys, index.reshape(keys.shape), ties.reshape(keys.shape)


def bin_indices(values: np.ndarray, groups: BinNDResult, mode: str) -> _Winners:
    """Find the finite extremum in each cell. Preserve input order, including repeated indices."""
    assigned = groups.model.particle_bin
    if assigned is None or assigned.shape != values.shape:
        raise ValueError("Extrema require the original particle membership in the same selection.")
    rows = np.flatnonzero(assigned >= 0)
    keys = np.arange(groups.nbins).reshape(groups.shape_bins)
    return _winning_rows(values, keys, rows, assigned[rows], mode)


def label_indices(values: np.ndarray, groups: Any, mode: str) -> _Winners:
    _reject_masked(groups)
    raw = _integer_column(groups, "labels")
    if len(raw) != len(values) or np.any(raw < 0):
        raise ValueError("Supply one nonnegative integer label per member.")
    rows = np.flatnonzero(raw)
    keys, slot = np.unique(raw[rows], return_inverse=True)
    return _winning_rows(values, keys, rows, slot, mode)


def particle_column(sim: SimSnap, name: str) -> Any:
    """Convert physical units, keeping dimensionless integer targets and companions exact."""
    with sim.lazy_derive_off:
        column = sim[name]
    if column.dtype.kind in "iu" and _unit(column) == units.Unit("1"):
        return column
    values, unit = _read(sim, name, None, allow_missing=True)
    return SimArray(values, unit)


def _gather(field: Any, index: np.ndarray, size: int) -> np.ndarray:
    array = _array(field)
    if array.shape[:1] != (size,):
        raise ValueError("Companion fields must share the target's first dimension.")
    out = np.full((*index.shape, *array.shape[1:]), np.nan if array.dtype.kind == "f" else 0, dtype=array.dtype)
    valid = index >= 0
    out[valid] = array[index[valid]]
    return SimArray(out, field.units) if units.has_unit(field) else out


def samples(values: Any, winners: _Winners, fields: Mapping[str, Any] | None = None, ids: Any = None) -> dict[str, Any]:
    keys, index, ties = winners
    result: dict[str, Any] = {
        "group_id": keys,
        "index": index,
        "valid": index >= 0,
        "tie_count": ties,
        "value": _gather(values, index, len(values)),
        "fields": {key: _gather(array, index, len(values)) for key, array in (fields or {}).items()},
    }
    if ids is not None:
        _reject_masked(ids)
        result["id"] = _gather(_integer_column(ids, "ids"), index, len(values))
    return result


_COLUMNS = ("group_id", "index", "valid", "tie_count", "value")


def _name(field: str) -> None:
    if not isinstance(field, str) or not field.strip():
        raise ValueError("Use a nonempty particle field name.")


def _validate(target: str, mode: str) -> None:
    _name(target)
    if mode not in ("min", "max"):
        raise ValueError("Supply mode 'min' or 'max'.")


def _component(component: int | None) -> int | None:
    if component is None:
        return None
    if isinstance(component, bool) or not isinstance(component, (int, np.integer)) or component < 0:
        raise ValueError("A vector component must be a nonnegative integer.")
    return int(component)


@dataclass(frozen=True)
class ExtremaQueries:
    """One scalar extremum and companion fields aligned with the winning members."""

    field: str
    mode: str
    id_field: str | None
    group_id: BinQuery[BinsArray]
    index: BinQuery[BinsArray]
    valid: BinQuery[BinsArray]
    tie_count: BinQuery[BinsArray]
    value: BinQuery[BinsArray]

    @property
    def id(self) -> BinQuery[BinsArray]:
        """Original integer particle ID, with zero as placeholder in invalid cells."""
        if self.id_field is None:
            raise ValueError("Choose id_field to request a particle ID.")
        return _column("id")(target=self.field, mode=self.mode, companion=self.id_field)

    def sample(self, field: str, *, component: int | None = None) -> BinQuery[BinsArray]:
        """Sample another scalar or one zero-based vector component at these same extrema."""
        _name(field)
        if field == self.field and component is None:
            return self.value
        if field == self.id_field and component is None:
            return self.id
        return _column("sample")(target=self.field, mode=self.mode, companion=field, component=_component(component))


def extrema(field: str, *, mode: str = "max", id_field: str | None = "iord") -> ExtremaQueries:
    """Find a finite min or max in each cell, keeping the first member in input order on ties.

    Use ``peak = grid.queries.extrema("rho")`` and
    ``grid[peak.sample("vel", component=0)]`` for the x velocity of the
    densest particle. Indices refer to the current view. Empty cells have
    index -1, zero integer samples and NaN floating samples. Consult
    ``grid[peak.valid]`` to distinguish missing members from ID zero.
    Only requesting an ID or companion reads the corresponding particle field.
    """
    _validate(field, mode)
    if id_field is not None:
        _name(id_field)
    return ExtremaQueries(field, mode, id_field, **{key: _column(key)(target=field, mode=mode) for key in _COLUMNS})


def _measure(bins: BinNDResult, target: str, mode: str) -> dict[str, Any]:
    column = particle_column(bins.sim, target)
    values = _array(column)
    if values.ndim != 1:
        raise ValueError("Supply a scalar target per member.")
    return samples(column, bin_indices(values, bins, mode))


def _sample(bins: BinNDResult, index: np.ndarray, key: str, field: str) -> np.ndarray:
    if key == "id":
        with bins.sim.lazy_derive_off:
            ids = bins.sim[field]
        _reject_masked(ids)
        column = _integer_column(ids, "ids")
    else:
        column = particle_column(bins.sim, field)
    return _gather(column, index, len(bins.sim))


def _select(values: np.ndarray, ndim: int, component: int | None) -> np.ndarray:
    if component is None:
        if values.ndim != ndim:
            raise ValueError("Select a component of a vector companion.")
        return values
    if values.ndim != ndim + 1 or component >= values.shape[-1]:
        raise ValueError("Choose an existing component of a vector companion.")
    return values[..., component]


@cache
def _column(key: str) -> Callable[..., BinQuery[BinsArray]]:
    @derived(name=f"extrema_{key}", version=1, raw=True, hidden=True)
    def measure(
        bins: BinNDResult, *, target: str = "", mode: str = "max", companion: str = "", component: int | None = None
    ) -> np.ndarray:
        _validate(target, mode)
        if key in ("id", "sample"):
            _name(companion)
        elif companion:
            raise ValueError("Only samples and IDs accept a companion field.")
        if component is not None and key != "sample":
            raise ValueError("Only a companion sample accepts a component.")
        component = _component(component)
        group = ("extrema", target, mode)
        result = bins.queries.group(group, lambda: _measure(bins, target, mode))
        if key in _COLUMNS:
            # Keep the internal winner table independent of writable public arrays.
            return result[key].copy() if key == "index" else result[key]
        values = bins.queries.group((*group, key, companion), lambda: _sample(bins, result["index"], key, companion))
        return _select(values, bins.ndim, component)

    return measure


@cache
def register() -> None:
    """Register parameterized extrema on ordinary particle grids of any dimension."""
    for key in (*_COLUMNS, "id", "sample"):
        _column(key)
