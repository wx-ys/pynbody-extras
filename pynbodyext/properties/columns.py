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

    Supply selected gas with mass and positive density. In the example each
    particle has volume 1 kpc³ and hydrogen density 1 cm^-3.

    Parameters
    ----------
    bins : BinND
        Two Cartesian axes in the selected projection frame.
    number_field : str or field, optional
        Physical species number density in cm^-3.
    element_field : str, optional
        Element mass fraction as an alternative to number_field.
    atomic_mass : mass, optional
        Mass of one atom, bare in g, required for converting mass to number.
    ion_fraction_field : str, optional
        Fraction of the selected element in the target ionization state.
    temperature_cuts : sequence, optional
        Increasing boundaries between thermal phases, bare in K.
    temperature_field : str, default "temp"
        Particle temperatures in K.

    Returns
    -------
    dict
        .run(sim).value contains column_density (cm^-2), count and pixel_area
        (kpc²), with phase_columns resolving the temperature axis.

    See Also
    --------
    CoveringFraction : Apply radial and angular selections to the column map.

    Notes
    -----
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

    For a number density n, add n (mass / rho) / pixel_area per particle.

    Examples
    --------
    Use gas at x = 0.5 and 1.5 kpc, y = 0.5 kpc, with opposite z velocities of -10
    and 10 km/s. The xy bin plan sky has edges [0, 1, 2] and [0, 1] kpc.

    >>> import numpy as np
    >>> from pynbodyext.properties import ColumnDensity
    >>> data = ColumnDensity(sky, "nH")(gas)
    >>> np.testing.assert_allclose(data["column_density"].in_units("kpc cm^-3"), 1)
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
        """Resolve temperature cuts in kelvin for splitting the projected column by gas phase."""
        return resolve_shell_params(runtime, super().resolve_params(runtime))

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, Any]:
        """Accumulate the selected species column per pixel, optionally split by temperature phase."""
        return project_columns(sim, params, params.bins)


@PostprocessorBase.dataclass
class CoveringFraction(PostprocessorBase[dict[str, SimArray]]):
    """Apply covering_fraction to a ColumnDensity source in a calculator graph.

    Parameters
    ----------
    threshold : scalar
        Inclusive column cut in cm^-2.
    radial_edges : array-like
        Increasing annular radii in kpc about the origin.
    pa_deg : float, default 0
        Sector direction from the first coordinate toward the second in degrees.
    half_angle_deg : float, default 90
        Half-width of each opposing sector in degrees.
    source : calculator
        ColumnDensity plan with physical pixel areas.

    Returns
    -------
    dict
        .run(sim).value contains valid_area and covered_area in kpc² plus the
        dimensionless covering_fraction per annulus.

    See Also
    --------
    covering_fraction : Work directly with a measured map and optional mask.

    Notes
    -----
    Divide the measured area reaching threshold by the valid area in each region.
    Finite zero columns count towards valid area. Here both particles represent 1
    kpc³ at nH = 1 cm^-3.

    Examples
    --------
    Use gas at x = 0.5 and 1.5 kpc, y = 0.5 kpc, with opposite z velocities of -10
    and 10 km/s. The xy bin plan sky has edges [0, 1, 2] and [0, 1] kpc.

    >>> import numpy as np
    >>> from pynbodyext.properties import CoveringFraction, ColumnDensity
    >>> src = ColumnDensity(sky, "nH")
    >>> out = CoveringFraction(1e20, [0, 2], source=src)(gas)
    >>> np.testing.assert_allclose(out["covering_fraction"], [1])
    """

    signature_name = "pynbodyext.properties.CoveringFraction"

    threshold: Any
    radial_edges: Any
    pa_deg: float = 0.0
    half_angle_deg: float = 90.0

    def process(self, value: Mapping[str, Any] | Field2D) -> dict[str, SimArray]:
        """Measure the area fraction reaching the column threshold in annuli and optional opposing sectors."""
        return covering_fraction(
            value, self.threshold, self.radial_edges, pa_deg=self.pa_deg, half_angle_deg=self.half_angle_deg
        )
