"""Gas Jeans scales and their resolution in the active particle selection."""

from typing import Any

from pynbody.snapshot import SimSnap

from pynbodyext.calculate.bins._measurements._jeans import evaluate, validate
from pynbodyext.calculate.bins._particle_inputs import optional_particle_inputs
from pynbodyext.calculate.nodes.base import CalculatorBase
from pynbodyext.calculate.nodes.properties import PropertyBase
from pynbodyext.calculate.params.fields import Param

__all__ = ["JeansAnalysis"]


@PropertyBase.dataclass
class JeansAnalysis(PropertyBase[dict[str, Any]]):
    """Resolve the Jeans scale of each gas element and optional radial bins.

    Parameters
    ----------
    bins : Bin1D, optional
        Untransformed radial grid on the same selection and frame.
    sound_speed_field : str, keyword-only, default cs
        Gas sound speed field convertible to km/s.
    sound_speed_model : str, keyword-only, default supplied
        Label documenting the supplied sound speed.
    dispersion_field : str, keyword-only, optional
        Three-dimensional turbulent RMS speed field.
    length_field : str, keyword-only, optional
        Resolution length field, e.g. smoothing length.
    length_factor : float, keyword-only, default 1.0
        Positive scale applied to the resolution length.
    mass_field : str, keyword-only, optional
        Particle mass field in physical mass units.
    resolution_length : length or calculator, keyword-only, optional
        Fixed length in kpc, alternative to length_field.
    resolution_mass : mass or calculator, keyword-only, optional
        Fixed mass in Msol, alternative to mass_field.
    min_length_ratio : float, keyword-only, default 1.0
        Minimum Jeans length divided by resolution length.
    min_mass_ratio : float, keyword-only, default 1.0
        Minimum Jeans mass divided by resolution mass.

    Returns
    -------
    dict
        ``.run(sim).value`` contains per-element jeans_length in kpc, jeans_mass in
        Msol, length_ratio, mass_ratio and a global unresolved_mass_fraction.

    See Also
    --------
    jeans_scales : Compute the physical length and mass directly.

    Notes
    -----
    Supply a physical sound speed field, optionally with a 3-D turbulent
    dispersion. Set sound_speed_model to record the input assumption,
    e.g. an effective equation of state for multiphase gas. This label
    does not change the supplied field. The default resolution length is the equal-volume cube
    width (mass/rho)^(1/3). Use length_field="smooth" for smoothing
    length or also length_factor=2 for a kernel extending to twice that
    length. Resolution mass defaults to particle mass. Use mass_field
    for an explicitly supplied kernel mass. Fixed resolution_length
    and resolution_mass use kpc and Msol for bare numbers.

    Both ratios must meet their inclusive minimum (one resolution element
    by default). Zero disables a cut. The global unresolved_mass_fraction
    covers the entire input, even outside bins. An optional Bin1D over
    r or rxy adds a mass-weighted profile with NaN means for empty bins.
    Apply any filter or transformation to the entire measurement.

    Examples
    --------
    For gas of density 1e7 Msol/kpc³ and mass 1e7 Msol per cell, supply sound speed cs.

    >>> from pynbodyext.properties import JeansAnalysis
    >>> import numpy as np
    >>> out = JeansAnalysis()(gas)
    >>> assert np.allclose(out["resolution_length"].in_units("kpc"), 1)
    """

    signature_name = "pynbodyext.properties.JeansAnalysis"

    bins: Param[Any] = Param(default=None)
    sound_speed_field: str = Param.static(default="cs", kw_only=True)
    sound_speed_model: str = Param.static(default="supplied", kw_only=True)
    dispersion_field: str | None = Param.static(default=None, kw_only=True)
    length_field: str | None = Param.static(default=None, kw_only=True)
    length_factor: float = Param.static(default=1.0, kw_only=True)
    mass_field: str | None = Param.static(default=None, kw_only=True)
    resolution_length: Param[Any] = Param(default=None, target_units="kpc", kw_only=True)
    resolution_mass: Param[Any] = Param(default=None, target_units="Msol", kw_only=True)
    min_length_ratio: float = Param.static(default=1.0, kw_only=True)
    min_mass_ratio: float = Param.static(default=1.0, kw_only=True)

    def __post_init__(self) -> None:
        if isinstance(self.bins, CalculatorBase) and (self.bins.scope.transforms or self.bins.scope.filter is not None):
            raise ValueError("Apply filters and transforms to JeansAnalysis or its Pipeline.")
        validate(self)

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, Any]:
        """Compare the Jeans length and mass with each gas element's resolution and summarize unresolved mass."""
        return evaluate(sim, optional_particle_inputs(params.bins), params)
