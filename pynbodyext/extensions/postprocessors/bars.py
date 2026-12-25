"""Recover a bar diagnostic from stored Fourier measurements."""

from collections.abc import Mapping
from typing import Any

from pynbodyext.calculate.bins._measurements._bars import _thresholds, bar_structure
from pynbodyext.calculate.nodes.base import CalculatorBase  # noqa: F401 - inherited source annotation
from pynbodyext.calculate.nodes.postprocessors import PostprocessorBase
from pynbodyext.calculate.params.fields import Param  # noqa: F401 - inherited source annotation

__all__ = ["BarStructure"]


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
