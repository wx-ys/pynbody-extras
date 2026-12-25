"""Prepare particle supports for point sampling and streamline integration."""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

from pynbody import units

from pynbodyext.util._particle_fields import coordinates, gas_scalar, gas_volume

if TYPE_CHECKING:
    import numpy as np
    from pynbody.snapshot import SimSnap


class ParticleSupports(NamedTuple):
    """Position and smoothing length in kpc, physical volume in kpc cubed."""

    position: np.ndarray
    smoothing: np.ndarray
    volume: np.ndarray


def particle_supports(sim: SimSnap, smooth_field: str) -> ParticleSupports:
    """Convert the current selection once, without constructing a search tree."""
    pos, scale = coordinates(sim, None)
    h = gas_scalar(sim, smooth_field, "kpc", positive=True)
    volume = gas_volume(sim) / units.kpc.in_units("cm") ** 3
    return ParticleSupports(pos * scale, h, volume)
