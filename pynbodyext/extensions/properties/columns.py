"""Element and ion columns and their projected area coverage."""

from typing import Any

from pynbody.array import SimArray
from pynbody.snapshot import SimSnap

from pynbodyext.calculate.bins._measurements._gas_maps import project_columns, validate_columns
from pynbodyext.calculate.bins.measurements import particle_inputs
from pynbodyext.calculate.bins.result import BinNDResult
from pynbodyext.calculate.nodes.properties import PropertyBase
from pynbodyext.calculate.params.fields import Param
from pynbodyext.calculate.runtime.runtime import CalcRuntime
from pynbodyext.extensions._shared.species import check_gas_input
from pynbodyext.extensions.properties._axes import _same_frame
from pynbodyext.extensions.properties._gas import resolve_shell_params

__all__ = ["ColumnDensity"]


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
    ion_fraction_field : str or GasSpeciesField, optional
        Fraction of the selected element in the target ionization state.
    temperature_cuts : sequence, optional
        Increasing boundaries between thermal phases, bare in K.
    temperature_field : str or GasSpeciesField, default "temp"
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
    Provide number_field in inverse volume (field name or a species selector),
    or element_field (mass fraction)
    and atomic_mass (mass of one atom, e.g. "16 m_p", bare values in g).
    In the latter case an optional ion_fraction_field is a number fraction
    relative to the parent element. Supply the ionization model upstream.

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
    signature_version = 1

    bins: Param[BinNDResult]
    number_field: Param[str | SimArray] | None = Param(default=None)
    element_field: str | None = Param.static(default=None, kw_only=True)
    atomic_mass: Param[Any] = Param(default=None, target_units="g", kw_only=True)
    ion_fraction_field: Param[str | SimArray] | None = Param(default=None, kw_only=True)
    temperature_cuts: Param[Any] = Param(default=(), target_units="K", kw_only=True)
    temperature_field: Param[str | SimArray] = Param(default="temp", kw_only=True)

    def __post_init__(self) -> None:
        check_gas_input(self.temperature_field, "temperature")
        if self.ion_fraction_field is not None:
            check_gas_input(self.ion_fraction_field, "ion_fraction")
        if self.number_field is not None:
            check_gas_input(self.number_field, "number")
        _same_frame(self.bins, "ColumnDensity")
        validate_columns(self)

    def resolve_params(self, runtime: CalcRuntime) -> dict[str, Any]:
        """Resolve temperature cuts in kelvin for splitting the projected column by gas phase."""
        return resolve_shell_params(runtime, super().resolve_params(runtime))

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, Any]:
        """Accumulate the selected species column per pixel, optionally split by temperature phase."""
        return project_columns(sim, params, particle_inputs(params.bins))
