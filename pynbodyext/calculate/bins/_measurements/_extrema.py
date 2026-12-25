"""Common-member extrema on live grids, including unsigned particle IDs."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.kernels.grids import _read
from pynbodyext.kernels.values import _array, _reject_masked, _unit
from pynbodyext.util.arrays import _id_array

if TYPE_CHECKING:
    from collections.abc import Mapping

    from pynbody.snapshot import SimSnap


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
