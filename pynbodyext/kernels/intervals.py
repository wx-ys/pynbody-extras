"""Interval assignment shared by binned measurements, catalogues and spectra."""

from dataclasses import dataclass

import numpy as np


def first_index(mask: np.ndarray) -> np.ndarray:
    """Index of each query's first True, with one past the final frame for absent hits."""
    first = np.argmax(mask, axis=0)
    first[~np.any(mask, axis=0)] = len(mask)
    return first


def _needs_exact_order(*columns: np.ndarray) -> bool:
    """Detect integers outside the consecutive range of the common float type."""
    common = np.result_type(*columns)
    if common.kind != "f":
        return False
    bits = np.finfo(common).nmant + 1
    limit = 1 << bits
    for column in columns:
        if column.dtype.kind in "iu" and column.dtype.itemsize * 8 > bits:
            if int(column.max()) > limit or int(column.min()) < -limit:
                return True
    return False


def assign_intervals(
    arr: np.ndarray, mins: np.ndarray, maxs: np.ndarray, *, include_rightmost: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """Assign one-dimensional samples to sorted intervals with -1 for misses."""
    # On contiguous floating-point axes only the two outer edges can
    # exclude a finite value. Compare arrays to preserve edge precision.
    if arr.dtype.kind == mins.dtype.kind == "f" and mins.dtype == maxs.dtype and np.array_equal(maxs[:-1], mins[1:]):
        valid = np.isfinite(arr)
        valid &= arr >= mins[:1]
        valid &= arr <= maxs[-1:] if include_rightmost else arr < maxs[-1:]
        indices = np.searchsorted(maxs[:-1], arr, side="right")
        indices[~valid] = -1
        return indices, valid

    axis_bin = np.full(arr.shape[0], -1, dtype=int)
    finite = np.isfinite(arr)
    if not np.any(finite):
        return axis_bin, finite

    # Python compares ints to floats without rounding the ints first. This
    # also handles signed and unsigned columns that would promote to float.
    if _needs_exact_order(arr, mins, maxs):
        arr, mins, maxs = arr.astype(object), mins.astype(object), maxs.astype(object)
    candidate = np.searchsorted(maxs, arr, side="right")
    if include_rightmost:
        candidate[arr == maxs[-1:]] = len(maxs) - 1

    candidate_valid = finite & (candidate >= 0) & (candidate < len(maxs))
    valid_positions = np.nonzero(candidate_valid)[0]
    if valid_positions.size:
        selected = candidate[valid_positions]
        in_interval = arr[valid_positions] >= mins[selected]
        if include_rightmost:
            in_interval &= (arr[valid_positions] < maxs[selected]) | (
                (selected == len(maxs) - 1) & (arr[valid_positions] == maxs[-1:])
            )
        else:
            in_interval &= arr[valid_positions] < maxs[selected]
        accepted = valid_positions[in_interval]
        axis_bin[accepted] = candidate[accepted]

    return axis_bin, axis_bin >= 0


@dataclass(frozen=True)
class SampleAxis:
    """Contiguous sample intervals with a closed final endpoint."""

    edges: np.ndarray

    def __post_init__(self) -> None:
        edges = self.edges
        if edges.ndim != 1 or edges.size < 2 or not np.isfinite(edges).all() or np.any(edges[1:] <= edges[:-1]):
            raise ValueError("Expected at least two finite, strictly increasing bin edges.")

    @property
    def nbins(self) -> int:
        """Return the number of intervals between sample edges."""
        return len(self.edges) - 1

    def assign(self, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Assign each sample to an interval and flag all valid rows."""
        arr = np.asarray(values)
        if arr.ndim != 1:
            raise ValueError("Sample values must be one-dimensional.")
        return assign_intervals(arr, self.edges[:-1], self.edges[1:])


def stable_rows(labels: np.ndarray, valid: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
    """Return counts and original row indices in stable group order, ignoring rejected rows."""
    rows = None if valid.all() else np.flatnonzero(valid)
    accepted = labels if rows is None else labels[rows]
    counts = np.bincount(accepted, minlength=size)
    # bincount rejects negatives and spans the largest accepted key. Compact
    # keys let NumPy use a stable radix sort even for a large particle table.
    if accepted.size >= 4096 and counts.size <= 65536:
        accepted = accepted.astype(np.uint16, copy=False)
    order = np.argsort(accepted, kind="stable")
    return counts, order if rows is None else rows[order]
