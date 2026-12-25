"""Flat bin labels for live grids and streams, and stable row ordering for grouped data."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from .axes import BinAxis


def assign_labels(
    axes: tuple[BinAxis, ...], values: tuple[Any, ...], n_particles: int
) -> tuple[np.ndarray, np.ndarray]:
    """Assign a block in axis order without sorting or allocating a per-bin row table."""
    axis_bins: list[np.ndarray] = []
    valid = np.ones(n_particles, dtype=bool)
    for axis, column in zip(axes, values, strict=True):
        labels, keep = axis.assign(column)
        if len(labels) != n_particles:
            raise ValueError(f"axis {axis.alias!r} prop length must match sim length.")
        axis_bins.append(labels)
        valid &= keep
    if len(axes) == 1:
        return axis_bins[0], valid
    if not valid.any():
        return np.full(n_particles, -1, dtype=int), valid
    # Clipping avoids gathering a copy of each axis. Reject invalid rows explicitly.
    flat = np.ravel_multi_index(axis_bins, tuple(axis.nbins for axis in axes), mode="clip")
    if not valid.all():
        flat[~valid] = -1
    return flat, valid


def stable_rows(labels: np.ndarray, valid: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
    """Return counts and original row indices in stable group order, ignoring rejected rows."""
    if valid.all():
        return np.bincount(labels, minlength=size), np.argsort(labels, kind="stable")
    rows = np.flatnonzero(valid)
    accepted = labels[rows]
    return np.bincount(accepted, minlength=size), rows[np.argsort(accepted, kind="stable")]
