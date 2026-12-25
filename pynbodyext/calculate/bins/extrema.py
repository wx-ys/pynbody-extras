"""Adapt live cell membership to the common-member extrema kernel."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from ._groups import query_aliases
from ._measurements._extrema import (
    _Winners,
    _winning_rows,
    label_indices as label_indices,
    particle_column as particle_column,
    samples as samples,
)
from ._values import _array

if TYPE_CHECKING:
    from .result import BinNDResult


def bin_indices(values: np.ndarray, groups: BinNDResult, mode: str) -> _Winners:
    """Find the finite extremum in each cell. Preserve input order, including repeated indices."""
    assigned = groups.model.particle_bin
    if assigned is None or assigned.shape != values.shape:
        raise ValueError("Extrema require the original particle membership in the same selection.")
    rows = np.flatnonzero(assigned >= 0)
    keys = np.arange(groups.nbins).reshape(groups.shape_bins)
    return _winning_rows(values, keys, rows, assigned[rows], mode)


def _measure(bins: BinNDResult, target: str, mode: str) -> dict[str, Any]:
    column = particle_column(bins.sim, target)
    values = _array(column)
    if values.ndim != 1:
        raise ValueError("Supply a scalar target per member.")
    return samples(column, bin_indices(values, bins, mode))


if TYPE_CHECKING:
    from pynbodyext.extensions.bin_derived.extrema import (
        ExtremaQueries as ExtremaQueries,
        extrema as extrema,
        register as register,
    )

__getattr__, __dir__ = query_aliases(globals(), "extrema", ("ExtremaQueries", "extrema"))
