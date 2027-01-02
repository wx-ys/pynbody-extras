"""Reduce an existing orbit integration inside a shared calculation graph."""

from typing import Any

from pynbodyext.analysis.orbits import OrbitTrack
from pynbodyext.analysis.schwarzschild import OrbitLibrary, build_library
from pynbodyext.analysis.schwarzschild.integration import occupation_settings
from pynbodyext.calculate.nodes.base import CalculatorBase  # noqa: F401 - generated source annotation
from pynbodyext.calculate.nodes.postprocessors import PostprocessorBase
from pynbodyext.calculate.params.fields import Param, record_init_value  # noqa: F401 - inherited source annotation


@PostprocessorBase.dataclass
class OrbitOccupations(PostprocessorBase[OrbitLibrary]):
    """Reduce integrated trajectories to unit occupations and candidate families.

    Parameters
    ----------
    max_samples : int or None, default 256
        Cap residence samples per orbit. None retains every output epoch.
    seed : int, default 0
        Nonnegative seed for stratified time sampling above the cap.
    max_drift : float or None, default 0.001
        Maximum relative energy or Jacobi drift. None disables this cut.
    min_cycles : float, default 0
        Minimum number of half-crossing pairs on the fastest figure axis.
    escape_radius : length, optional
        Flag any orbit with a saved radius beyond this kpc threshold.
    classify : bool, default False
        Request two-line frequency evidence for tracks of at least 32 times.
    bar_angle : angle, default 0
        Bar direction in the figure frame in radians, for classification.
    source : calculator
        An OrbitIntegration or another calculator returning an OrbitTrack.

    Returns
    -------
    OrbitLibrary
        The value under .run(sim).value retains the original column order,
        frame, sampling times, quality cuts and reusable phase samples.

    See Also
    --------
    build_library : Integrate large ensembles in batches with optional disk storage.
    OrbitFrequencies : Inspect resolved frequencies and resonances directly.

    Notes
    -----
    This reduction shares the upstream trajectory with other consumers in
    the same calculation. Projection and fitting can run after detachment.
    Finite integration and sampling introduce errors independent of drift.

    Examples
    --------
    >>> import pynbody
    >>> from pynbody.array import SimArray
    >>> from pynbodyext.properties import PotentialExpansion, OrbitIntegration, OrbitOccupations
    >>> sim = pynbody.new(star=1)
    >>> sim["pos"] = SimArray([[1, 0, 0]], "kpc")
    >>> sim["mass"] = SimArray([1.0e10], "Msol")
    >>> field = PotentialExpansion(1, nmax=0, lmax=0)
    >>> track = OrbitIntegration([1, 0, 0], [0, 60, 0], dt=0.1, steps=96, source=field)
    >>> assert len(OrbitOccupations(max_samples=32, source=track)(sim).dwell) == 32
    """

    signature_name = "pynbodyext.properties.OrbitOccupations"
    signature_version = 2

    max_samples: int | None = 256
    seed: int = 0
    max_drift: float | None = 1e-3
    min_cycles: float = 0.0
    escape_radius: Any = None
    classify: bool = False
    bar_angle: Any = 0.0

    def __post_init__(self) -> None:
        settings = occupation_settings(
            self.max_samples,
            self.seed,
            self.max_drift,
            self.min_cycles,
            self.escape_radius,
            self.classify,
            self.bar_angle,
        )
        for name, value in settings.items():
            setattr(self, name, value)
            record_init_value(self, name, value)

    def process(self, value: OrbitTrack) -> OrbitLibrary:
        """Reduce the measured trajectory without fitting or integrating another field."""
        if not isinstance(value, OrbitTrack):
            raise TypeError("OrbitOccupations requires an OrbitTrack.")
        return build_library(
            value,
            max_samples=self.max_samples,
            seed=self.seed,
            max_drift=self.max_drift,
            min_cycles=self.min_cycles,
            escape_radius=self.escape_radius,
            classify=self.classify,
            bar_angle=self.bar_angle,
        )
