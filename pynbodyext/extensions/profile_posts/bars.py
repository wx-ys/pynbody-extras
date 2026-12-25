"""Locate the peak ring of a bar in measured Fourier columns."""

from __future__ import annotations

from dataclasses import dataclass

from pynbodyext.calculate.bins._measurements._bars import _thresholds, bar_structure
from pynbodyext.calculate.bins.profiles import PeakBarResult, ProfileData, ProfilePost


@dataclass(frozen=True)
class PeakBar(ProfilePost[PeakBarResult], name="bar", requires=("A2", "angle2"), axis="rxy"):
    """Detect a coherent bar around the strongest m=2 ring in a radial profile.

    Apply to a detached ``rxy`` profile containing ``A2`` and ``angle2``
    from a centred, face-on stellar sample, or bind to its profile plan.

    Parameters
    ----------
    min_amplitude : float, default 0.2
        Inclusive lower bound on dimensionless ``A2`` in [0, 1].
    phase_tolerance_deg : float, default 10
        Maximum physical angle difference from the peak in [0, 90] degrees.
    min_bins : int, default 2
        Minimum number of contiguous qualifying rings, at least one.
    pattern_speed : bool, default False
        Also require ``pattern_speed2`` and report its value at the peak.

    Returns
    -------
    PeakBarResult
        ``.apply(profile)`` reports detection, the ring mask, strength,
        outer extent and peak radius (kpc), orientation (rad) and optional
        peak speed (km s^-1 kpc^-1).

    See Also
    --------
    pynbodyext.properties.bar_structure : Apply the criterion to Fourier arrays.
    pynbodyext.properties.DehnenBar : Include radial flux using particles.

    Notes
    -----
    Convert ring edges to kpc with the profile's stored context. The
    ``bar_structure`` calculation compares angles modulo 180 degrees
    on either side of the peak and stops at gaps or failed cuts.
    Too few qualifying rings give ``detected=False`` and NaN measurements.

    Examples
    --------
    Given a face-on stellar sample ``sim`` and ``rxy`` plan ``rings``, select
    columns once and apply the operation without further particle access.

    >>> from pynbodyext.calculate import PeakBar
    >>> profile = rings(sim).profile.select("A2", "angle2")
    >>> result = PeakBar(min_amplitude=0.3).apply(profile)
    >>> result.method
    'peak_ring'
    """

    min_amplitude: float = 0.2
    phase_tolerance_deg: float = 10.0
    min_bins: int = 2
    pattern_speed: bool = False

    def __post_init__(self) -> None:
        _thresholds(self.min_amplitude, self.phase_tolerance_deg, self.min_bins)
        if not isinstance(self.pattern_speed, bool):
            raise ValueError("pattern_speed must be a boolean.")

    @property
    def requires(self) -> tuple[str, ...]:
        """Require A2 and angle2, adding pattern_speed2 only for a peak-ring speed estimate."""
        return self._columns + (("pattern_speed2",) if self.pattern_speed else ())

    def process(self, value: ProfileData) -> PeakBarResult:
        """Detect a coherent m=2 bar and optionally report the pattern speed of its peak ring."""
        data = {
            "modes": (2,),
            "r_min": value.lower.in_units("kpc", **value.context),
            "r_max": value.upper.in_units("kpc", **value.context),
            "amplitude": value.columns["A2"][:, None],
            "angle": value.columns["angle2"][:, None],
        }
        if self.pattern_speed:
            data["pattern_speed"] = value.columns["pattern_speed2"][:, None]
        result = bar_structure(
            data, min_amplitude=self.min_amplitude, phase_tolerance_deg=self.phase_tolerance_deg, min_bins=self.min_bins
        )
        return PeakBarResult(result, method="peak_ring", peak_pattern_speed=result.pop("pattern_speed", None))
