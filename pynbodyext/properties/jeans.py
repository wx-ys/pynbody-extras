"""Gas Jeans scales and their resolution in the active particle selection."""

from typing import Any

from pynbody.snapshot import SimSnap

from pynbodyext.calculate import CalculatorBase, Param, PropertyBase
from pynbodyext.calculate.bins.jeans import evaluate, jeans_scales, validate

__all__ = ["JeansAnalysis", "jeans_scales"]


@PropertyBase.dataclass
class JeansAnalysis(PropertyBase[dict[str, Any]]):
    """Resolve the Jeans scale of each gas element and optional radial bins.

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
        return evaluate(sim, params.bins, params)
