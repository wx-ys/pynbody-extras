"""Mass-weighted Fourier patterns in annuli and a coherent bar diagnostic."""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap

from pynbodyext.calculate import BinNDResult, Param, PostprocessorBase, PropertyBase
from pynbodyext.calculate.params.fields import record_init_value

from ._gas import gas_scalar
from ._neighbourhood import check_integer
from .binding import _physical, _real_scalar
from .dynamics import _FREQUENCY, _SPEED, _geometry, _same_frame, _total

__all__ = ["FourierModes", "BarStructure", "bar_structure"]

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


@PropertyBase.dataclass
class FourierModes(PropertyBase[dict[str, Any]]):
    """Discrete mass-weighted harmonic coefficients on Bin1D("rxy").

    For every annulus and requested nonnegative integer m, compute
    C_m = sum(M exp(-i m phi)) / sum(M). Keep the exact particle angles.
    Arrays have shape (ring, mode), with mode numbers in modes. phase is
    arg(C_m) in radians. The physical angle is -phase/m modulo 2 pi/m.

    Positive pattern speeds follow rotation from +x to +y. At fixed current
    membership and mass, differentiate the argument analytically using
    each particle's instantaneous angular velocity. The m=2 mass harmonic
    and the additional inertia_pattern_speed generally differ because
    the latter also weights radius squared and includes radial motion.
    Both estimates use the supplied velocity frame. Set pattern_speed=False
    for photometric structure alone.

    Particles on the symmetry axis have no azimuth and are excluded.
    min_particles counts positive masses. Empty and undersampled rings
    have undefined coefficients. Suppress angles and speeds for m=0 or
    amplitudes <= 1e-12. Center and align the disk before measurement.
    """

    signature_name = "pynbodyext.properties.FourierModes"
    bins: Param[BinNDResult]
    modes: Sequence[int] = Param.static(default=(0, 1, 2, 3, 4, 5, 6), kw_only=True)
    min_particles: int = Param.static(default=1, kw_only=True)
    pattern_speed: bool = Param.static(default=True, kw_only=True)

    def __post_init__(self) -> None:
        _same_frame(self.bins)
        for mode in self.modes:
            check_integer(mode, "mode", minimum=0)
        if not len(self.modes) or len(set(self.modes)) != len(self.modes):
            raise ValueError("Supply distinct nonnegative modes.")
        self.modes = tuple(map(int, self.modes))
        record_init_value(self, "modes", self.modes)
        check_integer(self.min_particles, "min_particles")
        if not isinstance(self.pattern_speed, bool):
            raise ValueError("pattern_speed must be a boolean.")

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, Any]:
        bins = params.bins
        result = _geometry(sim, bins, "rxy")
        size = bins.nbins
        xyz = _physical(sim, "pos", "kpc")
        z = xyz[:, 0] + 1j * xyz[:, 1]
        mass = gas_scalar(sim, "mass", "Msol")
        group = bins.model.particle_bin
        keep = (group >= 0) & (z != 0) & (mass > 0)
        index, weight, z = group[keep], mass[keep], z[keep]
        total = _total(index, weight, size)
        count = np.bincount(index, minlength=size)
        valid = (count >= params.min_particles) & (total > 0)
        result.update(modes=params.modes, count=count, mass=SimArray(total, "Msol"))
        coeff = np.full((size, len(params.modes)), complex(np.nan, np.nan))
        angle = np.full(coeff.shape, np.nan)
        phase = np.full(coeff.shape, np.nan)
        if params.pattern_speed:
            speed = np.full(coeff.shape, np.nan)
            vel = _physical(sim, "vel", _SPEED)[keep]
            velocity = vel[:, 0] + 1j * vel[:, 1]
            omega = (velocity / z).imag
            result["inertia_pattern_speed"] = _inertia_rate(index, weight, z, velocity, valid)
        phi = np.angle(z)
        for j, m in enumerate(params.modes):
            wave = weight * np.exp(-1j * m * phi)
            moment = _sum_complex(index, wave, size)
            coeff[valid, j] = moment[valid] / total[valid]
            if m == 0:
                continue
            use = valid & (np.abs(coeff[:, j]) > _FLOOR)
            phase[use, j] = np.angle(moment[use])
            angle[use, j] = -phase[use, j] / m
            if params.pattern_speed:
                rate = _sum_complex(index, omega * wave, size)
                speed[use, j] = (rate[use] / moment[use]).real
        result.update(
            coefficient=coeff, amplitude=np.abs(coeff), phase=SimArray(phase, "rad"), angle=SimArray(angle, "rad")
        )
        if params.pattern_speed:
            result["pattern_speed"] = SimArray(speed, _FREQUENCY)
        return result


def _thresholds(min_amplitude: float, phase_tolerance_deg: float, min_bins: int) -> None:
    if not _real_scalar(min_amplitude) or not 0 <= min_amplitude <= 1:
        raise ValueError("min_amplitude must lie between zero and one.")
    if not _real_scalar(phase_tolerance_deg) or not 0 <= phase_tolerance_deg <= 90:
        raise ValueError("phase_tolerance_deg must lie between zero and 90.")
    check_integer(min_bins, "min_bins")


def bar_structure(
    data: Mapping[str, Any], *, min_amplitude: float = 0.2, phase_tolerance_deg: float = 10.0, min_bins: int = 2
) -> dict[str, Any]:
    """Measure the coherent m=2 interval containing the strongest annulus.

    Use a live or stored FourierModes result. The physical orientation is
    compared modulo 180 degrees to the angle at the peak. Stop at the first
    radial gap, weak amplitude, absent angle or excessive twist on either side.
    The innermost peak wins ties. Length is the last accepted outer radius.
    The strength, angle and optional pattern speed refer to the peak ring.
    Fewer than min_bins qualifying rings gives detected=False, an empty mask,
    and NaN measurements. Tighten the input radial coverage to restrict the
    search. This criterion alone cannot rule out spiral or tidal structure.
    """
    _thresholds(min_amplitude, phase_tolerance_deg, min_bins)
    modes = tuple(data["modes"])
    if modes.count(2) != 1:
        raise ValueError("Bar detection requires Fourier mode 2.")
    j = modes.index(2)
    lo, hi = (np.asarray(data[key].in_units("kpc"), dtype=float) for key in ("r_min", "r_max"))
    if lo.ndim != 1 or lo.shape != hi.shape or not np.isfinite([lo, hi]).all() or np.any(lo < 0) or np.any(hi <= lo):
        raise ValueError("Expected finite positive-width annuli.")

    def profile(name: str, unit: str | None = None) -> np.ndarray:
        array = np.asarray(data[name] if unit is None else data[name].in_units(unit), dtype=float)
        if array.shape != (len(lo), len(modes)):
            raise ValueError(f"{name} must have one row per ring and one column per mode.")
        return array[:, j]

    amplitude = profile("amplitude")
    angle = profile("angle", "rad")
    tolerance = 8 * np.finfo(float).eps
    eligible = np.isfinite(angle) & np.isfinite(amplitude) & (amplitude >= min_amplitude - tolerance)
    mask = np.zeros(len(lo), dtype=bool)
    peak = None
    if eligible.any():
        strongest = np.max(amplitude[eligible])
        peak = int(np.flatnonzero(eligible & (amplitude >= strongest - tolerance))[0])
        # Work in twice the physical angle to identify opposite bar ends.
        delta = 2 * (angle - angle[peak])
        twist = 0.5 * np.abs(np.arctan2(np.sin(delta), np.cos(delta)))
        eligible &= twist <= np.deg2rad(phase_tolerance_deg) + tolerance
        linked = np.isclose(hi[:-1], lo[1:], rtol=tolerance, atol=0)
        left = right = peak
        while left > 0 and linked[left - 1] and eligible[left - 1]:
            left -= 1
        while right + 1 < len(lo) and linked[right] and eligible[right + 1]:
            right += 1
        if right - left + 1 >= min_bins:
            mask[left : right + 1] = True
        else:
            peak = None
    measured: dict[str, Any] = {
        "detected": peak is not None,
        "mask": mask,
        "strength": float(amplitude[peak]) if peak is not None else np.nan,
        "peak_radius": SimArray((lo[peak] + hi[peak]) / 2 if peak is not None else np.nan, "kpc"),
        "length": SimArray(hi[right] if peak is not None else np.nan, "kpc"),
        "angle": SimArray(angle[peak] if peak is not None else np.nan, "rad"),
    }
    if "pattern_speed" in data:
        omega = profile("pattern_speed", _FREQUENCY)
        measured["pattern_speed"] = SimArray(omega[peak] if peak is not None else np.nan, _FREQUENCY)
    return measured


@PostprocessorBase.dataclass
class BarStructure(PostprocessorBase[dict[str, Any]]):
    """Apply bar_structure to a FourierModes source in the calculator DAG."""

    signature_name = "pynbodyext.properties.BarStructure"
    min_amplitude: float = 0.2
    phase_tolerance_deg: float = 10.0
    min_bins: int = 2

    def __post_init__(self) -> None:
        _thresholds(self.min_amplitude, self.phase_tolerance_deg, self.min_bins)

    def process(self, value: Mapping[str, Any]) -> dict[str, Any]:
        return bar_structure(
            value,
            min_amplitude=self.min_amplitude,
            phase_tolerance_deg=self.phase_tolerance_deg,
            min_bins=self.min_bins,
        )
