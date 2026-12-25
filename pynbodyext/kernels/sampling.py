"""Sample several particle fields with a common neighbourhood search."""

from typing import Any

import numpy as np
from pynbody import units
from pynbody.snapshot import SimSnap

from pynbodyext.kernels.grids import _BATCH, _accumulate, _kernel_pairs as _sph_pairs, _mean, _Pairs
from pynbodyext.kernels.neighbourhood import coordinates
from pynbodyext.util._particle_fields import gas_scalar, gas_volume


def _kernel_pairs(pos: np.ndarray, h: np.ndarray, targets: np.ndarray, box: Any) -> _Pairs:
    """Share one stream of neighbours across fields using this sampler's batch size."""
    return _sph_pairs(pos, h, targets, box, batch=_BATCH)


def _sample_sph(
    sim: SimSnap, points: np.ndarray, values: np.ndarray, smooth_field: str, box: float | None, normalize: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Accumulate all components with one spatial search and one coverage measure."""
    pos, scale = coordinates(sim, None)
    h = gas_scalar(sim, smooth_field, "kpc", positive=True)
    volume = gas_volume(sim) / units.kpc.in_units("cm") ** 3
    pairs = _kernel_pairs(pos * scale, h, points, box)
    total, norm = _accumulate(values, pairs, len(points), volume)
    return (_mean(total, norm) if normalize else total), norm
