"""Harmonics of individual particles and peak-centred bar measurements."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from pynbody.array import SimArray

from pynbodyext.kernels.dynamics import _FREQUENCY, _SPEED, _total
from pynbodyext.util._particle_fields import _physical, gas_scalar

from ._radial import _geometry

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pynbody.snapshot import SimSnap

    from pynbodyext.calculate.bins._particle_inputs import ParticleInputs

# Suppress angles of symmetric rings where the signal is roundoff alone.
_FLOOR = 1.0e-12


def _sum_complex(index: np.ndarray, values: np.ndarray, size: int) -> np.ndarray:
    return _total(index, values.real, size) + 1j * _total(index, values.imag, size)


def _inertia_rate(
    index: np.ndarray, mass: np.ndarray, z: np.ndarray, velocity: np.ndarray, valid: np.ndarray
) -> SimArray:
    """Equivalent to PatternSpeed, using complex second moments per ring."""
    size = len(valid)
    moment = _sum_complex(index, mass * z * z, size)
    # d(z²)/dt = 2 z dz/dt and the orientation is half the complex argument.
    half_derivative = _sum_complex(index, mass * z * velocity, size)
    scale = _total(index, mass * np.abs(z) ** 2, size)
    use = valid & (np.abs(moment) > _FLOOR * scale)
    omega = np.full(size, np.nan)
    omega[use] = (half_derivative[use] / moment[use]).imag
    return SimArray(omega, _FREQUENCY)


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
    if group is None:
        raise ValueError("Fourier modes require particle membership.")
    keep = (group >= 0) & (z != 0) & (mass > 0)
    index, weight, z = group[keep], mass[keep], z[keep]
    total = _total(index, weight, size)
    count = np.bincount(index, minlength=size)
    valid = (count >= min_particles) & (total > 0)
    result.update(modes=modes, count=count, mass=SimArray(total, "Msol"))
    coeff = np.full((size, len(modes)), complex(np.nan, np.nan))
    angle = np.full(coeff.shape, np.nan)
    phase = np.full(coeff.shape, np.nan)
    if pattern_speed:
        speed = np.full(coeff.shape, np.nan)
        vel = _physical(sim, "vel", _SPEED)[keep]
        velocity = vel[:, 0] + 1j * vel[:, 1]
        omega = (velocity / z).imag
        result["inertia_pattern_speed"] = _inertia_rate(index, weight, z, velocity, valid)
    phi = np.angle(z)
    for j, m in enumerate(modes):
        wave = weight * np.exp(-1j * m * phi)
        moment = _sum_complex(index, wave, size)
        coeff[valid, j] = moment[valid] / total[valid]
        if m == 0:
            continue
        use = valid & (np.abs(coeff[:, j]) > _FLOOR)
        phase[use, j] = np.angle(moment[use])
        angle[use, j] = -phase[use, j] / m
        if pattern_speed:
            rate = _sum_complex(index, omega * wave, size)
            speed[use, j] = (rate[use] / moment[use]).real
    result.update(
        coefficient=coeff, amplitude=np.abs(coeff), phase=SimArray(phase, "rad"), angle=SimArray(angle, "rad")
    )
    if pattern_speed:
        result["pattern_speed"] = SimArray(speed, _FREQUENCY)
    return result
