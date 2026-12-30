"""Shared measurements for radial queries and independent calculators."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from pynbodyext.calculate.bins._measurements import _bars, _dynamics, _radial
from pynbodyext.calculate.bins._measurements._dynamics import (
    circular as circular,
    rotation_settings as rotation_settings,
    softening_kpc as softening_kpc,
    stability as stability,
    tracer as tracer,
)
from pynbodyext.calculate.bins._measurements._shared import grouped

geometry = _radial._geometry

if TYPE_CHECKING:
    from pynbody.snapshot import SimSnap

    from pynbodyext.calculate.bins._particle_inputs import ParticleInputs


def fourier(
    sim: SimSnap, bins: ParticleInputs, modes: tuple[int, ...], min_particles: int, pattern_speed: bool
) -> dict[str, Any]:
    """Share harmonics only for the same ordered modes, support cut and velocity request."""
    return grouped(sim, bins, _bars.fourier_modes, modes, min_particles, pattern_speed)


def anisotropy(sim: SimSnap, bins: ParticleInputs) -> dict[str, Any]:
    """Measure velocity anisotropy once in this selection and frame."""
    return grouped(sim, bins, _dynamics.velocity_anisotropy)
