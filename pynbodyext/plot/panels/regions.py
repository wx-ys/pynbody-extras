"""Resolve page-order region templates or detector-order labels into one ID per pixel."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

Template = Sequence[Sequence[str]]


def owners(shape: tuple[int, int], names: set[str], regions: Template | None, labels: ArrayLike | None) -> np.ndarray:
    """Keep the first template row at the top and native label row zero at the bottom."""
    if (regions is None) == (labels is None):
        raise ValueError("Choose either regions or labels.")
    if regions is None:
        array = np.asarray(labels)
        if np.ma.is_masked(labels) or array.shape != shape or array.dtype.kind not in "UO":
            raise ValueError("Supply one unmasked string label per image pixel in [y, x] order.")
        if array.dtype.kind == "O" and not all(isinstance(x, str) for x in array.flat):
            raise ValueError("Pixel labels must be strings.")
        if set(np.unique(array)) != names:
            raise ValueError("Pixel labels must match the selected layer IDs.")
        return array

    rows = regions.replace(";", "\n").strip().splitlines() if isinstance(regions, str) else regions
    if any(not isinstance(row, (Sequence, np.ndarray)) or np.ma.is_masked(row) for row in rows):
        raise ValueError("Use rows of region IDs.")
    table = [list(row) for row in rows]
    ny, nx = shape
    nr = len(table)
    nc = len(table[0]) if table else 0
    if not 0 < nr <= ny or not 0 < nc <= nx or any(len(row) != nc for row in table):
        raise ValueError("Use a rectangular template with at least one pixel per cell.")
    if not all(isinstance(key, str) for row in table for key in row) or {key for row in table for key in row} != names:
        raise ValueError("Region IDs must match the selected layer IDs.")
    return np.asarray(table[::-1])[np.ix_(np.arange(ny) * nr // ny, np.arange(nx) * nc // nx)]
