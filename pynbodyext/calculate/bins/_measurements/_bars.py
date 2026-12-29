"""Harmonics of individual particles and peak-centred bar measurements."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from pynbodyext.kernels.bars import annular_harmonics
from pynbodyext.kernels.dynamics import _SPEED
from pynbodyext.util._particle_fields import _physical, gas_scalar

from ._radial import _geometry

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pynbody.snapshot import SimSnap

    from pynbodyext.calculate.bins._particle_inputs import ParticleInputs


def fourier_modes(
    sim: SimSnap, bins: ParticleInputs, modes: Sequence[int], min_particles: int, pattern_speed: bool
) -> dict[str, Any]:
    """Mass-weighted discrete harmonics. No velocities needed for photometry alone."""
    result = _geometry(sim, bins, "rxy")
    size = bins.nbins
    xyz = _physical(sim, "pos", "kpc")
    z = xyz[:, 0] + 1j * xyz[:, 1]
    mass = gas_scalar(sim, "mass", "Msol")
    group = bins.model.particle_bin
    assert group is not None
    keep = (group >= 0) & (z != 0) & (mass > 0)
    index, weight, z = group[keep], mass[keep], z[keep]
    velocity = None
    if pattern_speed:
        vel = _physical(sim, "vel", _SPEED)[keep]
        velocity = vel[:, 0] + 1j * vel[:, 1]
    result.update(annular_harmonics(index, weight, z, size, modes, min_particles, velocity))
    return result
