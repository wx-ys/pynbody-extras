"""Read SubLink topology from an HDF5 chunk or an illustris_python.loadTree mapping."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import nullcontext
from typing import TYPE_CHECKING, Any

import h5py
import numpy as np

if TYPE_CHECKING:
    from os import PathLike

FIELDS = ("SubhaloID", "SnapNum", "SubfindID", "DescendantID", "FirstProgenitorID")
_OPTIONAL = ("TreeID", "NextProgenitorID")
_BLOCK_ROWS = 262_144
_INT64_MAX = np.iinfo(np.int64).max


def _integers(column: Any, name: str, rows: slice) -> np.ndarray:
    values = column[rows]
    if values.dtype.kind == "u" and values.size and int(values.max()) > _INT64_MAX:
        raise ValueError(f"{name} exceeds the signed int64 range")
    return values


def validate_key(root: tuple[int, int]) -> None:
    if (
        not isinstance(root, tuple)
        or len(root) != 2
        or any(
            isinstance(key, bool) or not isinstance(key, (int, np.integer)) or not 0 <= int(key) <= _INT64_MAX
            for key in root
        )
    ):
        raise ValueError("SubLink key must be a nonnegative integer pair (SnapNum, SubfindID)")


def _root_row(columns: dict[str, Any], root: tuple[int, int]) -> int:
    validate_key(root)
    found = None
    size = len(columns["SnapNum"])
    for start in range(0, size, _BLOCK_ROWS):
        rows = slice(start, min(start + _BLOCK_ROWS, size))
        snap = _integers(columns["SnapNum"], "SnapNum", rows)
        ids = _integers(columns["SubfindID"], "SubfindID", rows)
        matches = np.flatnonzero((snap == root[0]) & (ids == root[1]))
        if matches.size:
            if matches.size > 1 or found is not None:
                raise ValueError(f"ambiguous SubLink root {root}")
            found = start + int(matches[0])
    if found is None:
        raise KeyError(f"SubLink root {root} not found")
    return found


def _subtree(columns: dict[str, Any], root: tuple[int, int]) -> slice:
    """SubLink numbers each subtree consecutively in depth-first order."""
    row = _root_row(columns, root)
    first = int(columns["SubhaloID"][row])
    last = int(columns["LastProgenitorID"][row])
    stop = row + (last - first) + 1
    # loadTree(onlyMPB=True) keeps the original LastProgenitorID in a
    # shorter array. HDF5 chunks, in contrast, must contain the entire interval.
    if isinstance(columns["SubhaloID"], np.ndarray):
        stop = min(stop, len(columns["SubhaloID"]))
    if not 0 <= first <= last <= _INT64_MAX or stop > len(columns["SubhaloID"]):
        raise ValueError("invalid SubhaloID / LastProgenitorID interval")
    return slice(row, stop)


def read_columns(
    source: str | PathLike[str] | Mapping[str, Any], *, root: tuple[int, int] | None = None
) -> dict[str, np.ndarray]:
    """Read only topology fields, leaving pointers outside a cutout unchanged.

    With a root and LastProgenitorID, locate and validate its contiguous subtree.
    Without the offset column, return all rows for traversal by the graph reader.
    """
    with nullcontext(source) if isinstance(source, Mapping) else h5py.File(source, "r") as data:
        fields = FIELDS + tuple(name for name in _OPTIONAL if name in data)
        indexed = root is not None and "LastProgenitorID" in data
        columns: dict[str, Any] = {}
        for name in fields + (("LastProgenitorID",) if indexed else ()):
            if name not in data:
                raise ValueError(f"missing SubLink column {name}")
            item = data[name]
            column = item if isinstance(item, h5py.Dataset) else np.asarray(item)
            if column.ndim != 1 or column.dtype.kind not in "iu":
                raise ValueError(f"{name} must be a one-dimensional integer column")
            if columns and len(column) != len(columns["SubhaloID"]):
                raise ValueError(f"{name} length differs from SubhaloID")
            columns[name] = column

        rows = _subtree(columns, root) if root is not None and indexed else slice(None)
        result = {name: _integers(columns[name], name, rows) for name in fields}

    if indexed:
        if not np.all(np.diff(result["SubhaloID"].astype(np.int64, copy=False)) == 1):
            raise ValueError("subtree SubhaloID values are not consecutive")
        if "TreeID" in result and np.any(result["TreeID"] != result["TreeID"][0]):
            raise ValueError("subtree crosses a TreeID boundary")
    elif root is not None:
        _root_row(result, root)
    return result
