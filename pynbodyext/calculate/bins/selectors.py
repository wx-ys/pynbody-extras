"""Normalisation and validation of bin-index selectors."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from pynbodyext.util._integers import is_integer


def is_int_sequence(value: Any) -> bool:
    """Route even ambiguous integer-like lists away from particle indexing."""
    if isinstance(value, (str, bytes)):
        return False
    if not isinstance(value, Sequence):
        return False
    return all(isinstance(item, (int, np.integer, np.bool_)) for item in value) and not is_bool_array(value)


def is_bool_array(value: Any) -> bool:
    if np.ma.is_masked(value):
        raise ValueError("A particle or bin selector cannot contain masked entries.")
    arr = np.asarray(value)
    return arr.ndim == 1 and arr.dtype == np.dtype(np.bool_)


def _normalize_selector(selector: Any, size: int, *, axis: bool) -> np.ndarray:
    """Normalize flat and per-axis indices using the same bounds and mask rules."""
    label = "axis bin" if axis else "bin"
    if is_integer(selector):
        index = int(selector)
        if index < 0:
            index += size
        if not 0 <= index < size:
            raise IndexError(f"{label} index out of range.")
        return np.asarray([index], dtype=int)
    if isinstance(selector, slice):
        return np.asarray(range(*selector.indices(size)), dtype=int)
    if is_bool_array(selector):
        mask = np.asarray(selector, dtype=bool)
        if len(mask) != size:
            if axis:
                raise ValueError("Axis boolean selector length mismatch.")
            raise ValueError("Boolean bin mask length must match total_nbins.")
        return np.flatnonzero(mask).astype(int, copy=False)
    if (
        isinstance(selector, Sequence)
        and not isinstance(selector, (str, bytes))
        and all(is_integer(i) for i in selector)
    ):
        indices = np.asarray(selector, dtype=int)
        indices[indices < 0] += size
        if np.any((indices < 0) | (indices >= size)):
            raise IndexError(f"{label} index out of range.")
        if len(np.unique(indices)) != len(indices):
            raise ValueError(f"Repeated {label} indices are not allowed.")
        return indices
    raise TypeError("Unsupported axis selector." if axis else "Unsupported bin selector.")


def normalize_flat_bin_selector(selector: Any, nbins: int) -> np.ndarray:
    return _normalize_selector(selector, nbins, axis=False)


def normalize_axis_selector(selector: Any, axis_size: int) -> np.ndarray:
    return _normalize_selector(selector, axis_size, axis=True)


def normalize_nd_bin_selector(selector: tuple[Any, ...], shape_bins: tuple[int, ...]) -> np.ndarray:
    ellipsis_positions = [index for index, part in enumerate(selector) if part is Ellipsis]
    if ellipsis_positions:
        if len(ellipsis_positions) > 1:
            raise IndexError("Only one ellipsis is allowed in a bin selector.")
        pos = ellipsis_positions[0]
        fill = len(shape_bins) - (len(selector) - 1)
        selector = selector[:pos] + (slice(None),) * fill + selector[pos + 1 :]

    if len(selector) != len(shape_bins):
        raise IndexError("ND bin selector length must match ndim.")

    per_axis = [normalize_axis_selector(part, size) for part, size in zip(selector, shape_bins, strict=True)]
    if any(len(axis_indices) == 0 for axis_indices in per_axis):
        return np.asarray([], dtype=int)
    mesh = np.meshgrid(*per_axis, indexing="ij")
    flat = np.ravel_multi_index(tuple(item.ravel() for item in mesh), shape_bins, order="C")
    return np.asarray(flat, dtype=int)
