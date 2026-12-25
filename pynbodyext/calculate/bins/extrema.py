"""Adapt live cell membership to the common-member extrema kernel."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from pynbodyext.kernels.extrema import _Winners, _winning_rows, samples
from pynbodyext.kernels.values import _array
from pynbodyext.util._particle_fields import particle_column

if TYPE_CHECKING:
    from ._particle_inputs import ParticleInputs


def bin_indices(values: np.ndarray, groups: ParticleInputs, mode: str) -> _Winners:
    """Find the finite extremum in each cell. Preserve input order, including repeated indices."""
    assigned = groups.model.particle_bin
    if assigned is None or assigned.shape != values.shape:
        raise ValueError("Extrema require the original particle membership in the same selection.")
    rows = np.flatnonzero(assigned >= 0)
    keys = np.arange(groups.nbins).reshape(groups.shape_bins)
    return _winning_rows(values, keys, rows, assigned[rows], mode)


def _measure(bins: ParticleInputs, target: str, mode: str) -> dict[str, Any]:
    column = particle_column(bins.sim, target)
    values = _array(column)
    if values.ndim != 1:
        raise ValueError("Supply a scalar target per member.")
    return samples(column, bin_indices(values, bins, mode))
