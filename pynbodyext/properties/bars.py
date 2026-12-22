"""Mass-weighted Fourier patterns in annuli and a coherent bar diagnostic."""

from collections.abc import Mapping, Sequence
from typing import Any

from pynbody.snapshot import SimSnap

from pynbodyext.calculate import BinNDResult, Param, PostprocessorBase, PropertyBase
from pynbodyext.calculate.bins._bars import _thresholds, bar_structure, fourier_modes
from pynbodyext.calculate.params.fields import record_init_value
from pynbodyext.util._integers import check_integer

from .dynamics import _same_frame

__all__ = ["FourierModes", "BarStructure", "bar_structure"]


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
        return fourier_modes(sim, params.bins, params.modes, params.min_particles, params.pattern_speed)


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
