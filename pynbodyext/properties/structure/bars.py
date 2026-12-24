"""Mass-weighted Fourier patterns in annuli and a coherent bar diagnostic."""

from collections.abc import Mapping, Sequence
from typing import Any

from pynbody.snapshot import SimSnap

from pynbodyext.calculate import BinNDResult, Param, PostprocessorBase, PropertyBase
from pynbodyext.calculate.bins._measurements._bars import _thresholds, bar_structure, fourier_modes
from pynbodyext.calculate.params.fields import record_init_value
from pynbodyext.util._integers import check_integer

from .dynamics import _same_frame

__all__ = ["FourierModes", "BarStructure", "bar_structure"]


@PropertyBase.dataclass
class FourierModes(PropertyBase[dict[str, Any]]):
    """Measure mass-weighted azimuthal harmonics and optional pattern speeds in annuli.

    Select the stellar disc, centre it and align it with the xy plane.
    Supply finite ``pos`` and nonnegative ``mass`` with physical units.
    For speeds, also supply ``vel`` in the disc rest frame.

    Parameters
    ----------
    bins : Bin1D or BinNDResult
        Ordered, non-overlapping ``rxy`` annuli with particle membership
        in the same frame and selection. Apply transforms to the measurement.
    modes : sequence of int, default (0, 1, 2, 3, 4, 5, 6)
        Distinct nonnegative harmonics in output order. Include 2 for a bar.
    min_particles : int, default 1
        Minimum count of positive-mass particles off the symmetry axis per ring.
    pattern_speed : bool, default True
        Compute both harmonic and inertia rates. False skips velocity access.

    Returns
    -------
    dict
        ``.run(sim).value`` contains ``r_min``, ``r_max``, ``radius`` (kpc),
        ``count`` and ``mass`` (Msol) per ring. Columns follow ``modes``.
        ``coefficient``, ``amplitude``, ``phase`` and ``angle`` have shape
        (ring, mode), with both angles in radians. Optional ``pattern_speed``
        has the same shape and ``inertia_pattern_speed`` has one value per
        ring, both in km s^-1 kpc^-1.

    See Also
    --------
    BarStructure : Find the coherent interval around the strongest m=2 ring.
    DehnenBar : Measure a smooth-window rate including radial flux.
    pynbodyext.properties.generic.PatternSpeed : Whole-sample inertia rate.

    Notes
    -----
    At each particle's exact azimuth, set ``w = M exp(-i m phi)``.
    The coefficient is ``C_m = sum(w) / sum(M)``, the amplitude is its
    modulus, the phase is ``arg(C_m)`` and the physical angle is
    ``-arg(C_m) / m`` modulo ``2 pi / m``. At fixed membership and mass,
    the angle derivative is ``Re(sum(w dphi/dt) / sum(w))``, positive
    from +x to +y. The inertia estimate includes radius-squared weighting
    and radial motion, so it can differ from the m=2 harmonic rate.

    Empty and undersampled rings give NaN coefficients. Phase, angle and
    harmonic rate are NaN for m=0 or amplitudes at or below 1e-12.
    The inertia rate has its own quadrupole threshold.

    Examples
    --------
    For a face-on stellar sample ``sim`` and a ``Bin1D("rxy")`` plan ``rings``,
    request only the second harmonic without reading velocities.

    >>> from pynbodyext.properties import FourierModes
    >>> data = FourierModes(rings, modes=(2,), pattern_speed=False).run(sim).value
    >>> a2 = data["amplitude"][:, 0]
    >>> "pattern_speed" in data
    False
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
        """Compute mass-weighted harmonics in each annulus and optionally their instantaneous pattern speeds."""
        return fourier_modes(sim, params.bins, params.modes, params.min_particles, params.pattern_speed)


@PostprocessorBase.dataclass
class BarStructure(PostprocessorBase[dict[str, Any]]):
    """Bind a coherent m=2 bar measurement to a FourierModes calculator.

    Parameters
    ----------
    min_amplitude : float, default 0.2
        Inclusive lower bound on the mass harmonic amplitude in [0, 1].
    phase_tolerance_deg : float, default 10
        Maximum physical angle difference from the peak in [0, 90] degrees.
    min_bins : int, default 2
        Minimum number of contiguous qualifying rings, at least one.
    source : Calculator, keyword-only
        Calculator producing a ``FourierModes`` mapping with m=2. Select
        and align the disc upstream. Pass saved values to ``bar_structure``.

    Returns
    -------
    dict
        ``.run(sim).value`` contains ``detected``, a Boolean ring ``mask``,
        ``length`` and ``peak_radius`` (kpc), peak ``strength`` and ``angle``
        (rad), plus ``pattern_speed`` (km s^-1 kpc^-1) when available.

    See Also
    --------
    bar_structure : Apply the same criterion directly to measured values.
    pynbodyext.calculate.PeakBar : Apply the criterion to profile columns.

    Notes
    -----
    ``bar_structure`` grows a contiguous interval around the strongest
    qualifying ring, comparing orientations modulo 180 degrees. Length
    is the outer edge of that interval. Speed is local to the peak ring.
    Too few rings give ``detected=False``, an empty selection and NaN
    measurements. Coherent spiral structure can also pass these cuts.

    Examples
    --------
    For a centred, face-on stellar sample ``sim`` and ``rxy`` plan ``rings``,
    keep the upstream calculation reusable.

    >>> from pynbodyext.properties import BarStructure, FourierModes
    >>> modes = FourierModes(rings, modes=(2,), pattern_speed=False)
    >>> bar = BarStructure(source=modes).run(sim).value
    >>> length_kpc = float(bar["length"]) if bar["detected"] else None
    """

    signature_name = "pynbodyext.properties.BarStructure"
    min_amplitude: float = 0.2
    phase_tolerance_deg: float = 10.0
    min_bins: int = 2

    def __post_init__(self) -> None:
        _thresholds(self.min_amplitude, self.phase_tolerance_deg, self.min_bins)

    def process(self, value: Mapping[str, Any]) -> dict[str, Any]:
        """Trace the coherent m=2 region around the amplitude peak using the configured phase tolerance."""
        return bar_structure(
            value,
            min_amplitude=self.min_amplitude,
            phase_tolerance_deg=self.phase_tolerance_deg,
            min_bins=self.min_bins,
        )
