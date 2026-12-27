"""Integrate the phase-space density measured by an upstream particle calculator."""

from typing import Any

from pynbodyext.analysis.phase_space import PhaseSpaceCurve, PhaseSpaceEstimate
from pynbodyext.calculate.nodes.base import CalculatorBase  # noqa: F401 - generated source annotation
from pynbodyext.calculate.nodes.postprocessors import PostprocessorBase
from pynbodyext.calculate.params.fields import Param, record_init_value  # noqa: F401 - generated source annotation
from pynbodyext.kernels._phase_space import thresholds

__all__ = ["PhaseSpaceDistribution"]


@PostprocessorBase.dataclass
class PhaseSpaceDistribution(PostprocessorBase[PhaseSpaceCurve]):
    """Integrate mass, phase volume and excess mass from a particle density calculator.

    Parameters
    ----------
    thresholds : array-like, optional
        Increasing nonnegative densities in Msol kpc⁻³ (km/s)⁻³. By default
        include zero and logarithmic thresholds across the resolved range.
    source : calculator
        Supply a particle PhaseSpaceEstimate with masses.

    Returns
    -------
    PhaseSpaceCurve
        The value of calc.run(sim) contains the strict upper tails and
        Dehnen excess mass for each threshold, plus bin integrals.

    See Also
    --------
    PhaseSpaceDensity : Measure a particle selection.
    phase_space_distribution : Reduce physical arrays directly.

    Notes
    -----
    Each resolved particle with fᵢ above f₀ contributes mass mᵢ,
    phase volume mᵢ/fᵢ and excess mass mᵢ(1−f₀/fᵢ). Missing densities
    contribute only to unresolved_mass. Set the same physical thresholds
    when comparing different outputs.

    Examples
    --------
    Use a stellar selection named stars with well-resolved velocities.

    >>> from pynbodyext.properties import PhaseSpaceDensity, PhaseSpaceDistribution
    >>> plan = PhaseSpaceDistribution([0, 1, 10], source=PhaseSpaceDensity())
    >>> curve = plan(stars)
    >>> assert curve.excess_mass.shape == (3,)
    """

    signature_name = "pynbodyext.properties.PhaseSpaceDistribution"

    thresholds: Any = None

    def __post_init__(self) -> None:
        if self.thresholds is not None:
            self.thresholds = tuple(thresholds(self.thresholds).tolist())
            record_init_value(self, "thresholds", self.thresholds)

    def process(self, value: Any) -> PhaseSpaceCurve:
        """Reduce a measured particle field without accessing the snapshot."""
        if not isinstance(value, PhaseSpaceEstimate):
            raise TypeError("source must provide a PhaseSpaceEstimate.")
        return value.distribution(self.thresholds)
