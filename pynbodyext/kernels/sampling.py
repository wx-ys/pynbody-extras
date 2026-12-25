"""Sample several particle fields with a common neighbourhood search."""

from typing import TYPE_CHECKING, Any

import numpy as np

from pynbodyext.kernels.grids import _BATCH, _accumulate, _kernel_pairs as _sph_pairs, _mean, _Pairs

if TYPE_CHECKING:
    from pynbodyext.util._sph_inputs import ParticleSupports


def _kernel_pairs(pos: np.ndarray, h: np.ndarray, targets: np.ndarray, box: Any) -> _Pairs:
    """Share one stream of neighbours across fields using this sampler's batch size."""
    return _sph_pairs(pos, h, targets, box, batch=_BATCH)


def _sample_sph(
    supports: "ParticleSupports", points: np.ndarray, values: np.ndarray, box: float | None, normalize: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Accumulate all components with one spatial search and one coverage measure."""
    pos, h, volume = supports
    pairs = _kernel_pairs(pos, h, points, box)
    total, norm = _accumulate(values, pairs, len(points), volume)
    return (_mean(total, norm) if normalize else total), norm
