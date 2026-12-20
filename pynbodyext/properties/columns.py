"""Element and ion columns and their projected area coverage."""

from collections.abc import Mapping
from typing import Any

from pynbody.array import SimArray
from pynbody.snapshot import SimSnap

from pynbodyext.calculate import BinNDResult, CalcRuntime, CalculatorBase, Param, PostprocessorBase, PropertyBase
from pynbodyext.calculate.bins._gas_maps import (
    _nuclei as _nuclei,
    _scalar as _scalar,
    project_columns,
    validate_columns,
)
from pynbodyext.calculate.bins.arrays import Field2D
from pynbodyext.calculate.bins.gas_maps import covering_fraction as covering_fraction

from ._gas import resolve_shell_params
from .species import check_gas_input

__all__ = ["ColumnDensity", "CoveringFraction", "covering_fraction"]


@PropertyBase.dataclass
class ColumnDensity(PropertyBase[dict[str, Any]]):
    """Integrate a supplied species through the selected gas into Cartesian pixels.

    Provide number_field in inverse volume (field name or GasSpecies.field),
    or element_field (mass fraction)
    and atomic_mass (mass of one atom, e.g. "16 m_p", bare values in g).
    In the latter case an optional ion_fraction_field is a number fraction
    relative to the parent element. No ionization model is evaluated.

    Each particle contributes to the pixel containing its centre. Apply
    depth cuts and frame changes to this property or the enclosing Pipeline.
    The column_density map uses bin order (nx, ny), in cm^-2. phase_columns
    adds a final temperature axis, with ties going into the hotter phase.
    Empty pixels contribute zero. Use an explicit mask for missing coverage.
    """

    signature_name = "pynbodyext.properties.ColumnDensity"

    bins: Param[BinNDResult]
    number_field: Param[str | SimArray] | None = Param(default=None)
    element_field: str | None = Param.static(default=None, kw_only=True)
    atomic_mass: Param[Any] = Param(default=None, target_units="g", kw_only=True)
    ion_fraction_field: str | None = Param.static(default=None, kw_only=True)
    temperature_cuts: Param[Any] = Param(default=(), target_units="K", kw_only=True)
    temperature_field: str = Param.static(default="temp", kw_only=True)

    def __post_init__(self) -> None:
        if self.number_field is not None:
            check_gas_input(self.number_field, "number")
        if isinstance(self.bins, CalculatorBase) and self.bins.scope.transforms:
            raise ValueError("Apply transforms to ColumnDensity or its Pipeline instead of bins.")
        validate_columns(self)

    def resolve_params(self, runtime: CalcRuntime) -> dict[str, Any]:
        return resolve_shell_params(runtime, super().resolve_params(runtime))

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, Any]:
        return project_columns(sim, params, params.bins)


@PostprocessorBase.dataclass
class CoveringFraction(PostprocessorBase[dict[str, SimArray]]):
    """Apply covering_fraction to a ColumnDensity source in a calculator graph."""

    signature_name = "pynbodyext.properties.CoveringFraction"

    threshold: Any
    radial_edges: Any
    pa_deg: float = 0.0
    half_angle_deg: float = 90.0

    def process(self, value: Mapping[str, Any] | Field2D) -> dict[str, SimArray]:
        return covering_fraction(
            value, self.threshold, self.radial_edges, pa_deg=self.pa_deg, half_angle_deg=self.half_angle_deg
        )
