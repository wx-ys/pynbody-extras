"""Grid-local sharing for scientific measurements with immutable resolved settings."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable

    from pynbody.snapshot import SimSnap

    from pynbodyext.calculate.bins._particle_inputs import ParticleInputs


def grouped(
    sim: SimSnap, bins: ParticleInputs, kernel: Callable[..., dict[str, Any]], *settings: Any, **options: Any
) -> dict[str, Any]:
    """Share one private result on this grid, including its view and measurement frame.

    Callers normalize all physical inputs before lookup. Unkeyed selections,
    mutable inputs and integrated measurements must bypass this path. The live
    query service owns invalidation. Its public columns copy the selected data.
    """
    if sim is not bins.sim:
        raise ValueError("bins must use the same particle view. Select the target with component.")
    key = (kernel, settings, tuple(sorted(options.items())))
    return bins.queries.group(key, lambda: kernel(sim, bins, *settings, **options))


def owned(data: dict[str, Any]) -> dict[str, Any]:
    """Detach the small per-bin products before a Property returns or augments them."""
    return {
        name: owned(value) if isinstance(value, dict) else value.copy() if isinstance(value, np.ndarray) else value
        for name, value in data.items()
    }
