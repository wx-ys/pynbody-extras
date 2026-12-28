"""Validated pixel assignments shared by gas projections and spectral cubes."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from pynbodyext.calculate.bins._particle_inputs import particle_inputs
from pynbodyext.calculate.bins._projection import _grid

if TYPE_CHECKING:
    import numpy as np
    from pynbody.snapshot import SimSnap

    from pynbodyext.calculate.bins.result import BinNDResult


def pixels(sim: SimSnap, grid: BinNDResult) -> tuple[dict[str, Any], np.ndarray, tuple[int, ...]]:
    """Return geometry, a borrowed pixel index per particle and the output shape."""
    inputs = particle_inputs(grid)
    geometry, group = _grid(sim, inputs)
    return geometry, group, inputs.shape_bins
