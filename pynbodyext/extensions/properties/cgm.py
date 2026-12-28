"""Gas phase budgets and thermodynamics in concentric spherical shells."""

from typing import Any

import numpy as np
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap

from pynbodyext.calculate.bins.measurements.halo import measure_cgm
from pynbodyext.calculate.nodes._sequences import freeze_axis
from pynbodyext.calculate.nodes.properties import PropertyBase
from pynbodyext.calculate.params.fields import Param
from pynbodyext.calculate.runtime.runtime import CalcRuntime
from pynbodyext.extensions._shared.species import check_gas_input
from pynbodyext.extensions.properties._cgm import _check_cooling_inputs, resolve_cooling_params
from pynbodyext.extensions.properties._gas import shell_axis

__all__ = ["CGMProfile"]


@PropertyBase.dataclass
class CGMProfile(PropertyBase[dict[str, np.ndarray]]):
    """Measure circumgalactic gas in spherical shells and temperature phases.

    Parameters
    ----------
    radial_edges : sequence or calculator
        Increasing nonnegative radii in position units or with explicit units.
        Each shell includes its lower edge and excludes its upper edge.
        A shell starting at zero includes particles at the origin.
    temperature_cuts : sequence, optional
        Increasing positive cuts in K or with explicit units. A particle on
        a cut belongs to the hotter phase. Omit for one phase.
    electron_field, hydrogen_field : str or GasSpeciesField
        Electron and hydrogen nucleus number densities, default "ne" and "nH".
        Both must have inverse volume units.
    temperature_field : str or GasSpeciesField, default "temp"
        Gas temperature.
    cooling_time_field : str or GasSpeciesField, optional
        Supply nonnegative times for every particle or a gas model's
        cooling_time that excludes nonpositive losses.
    cooling_rate_field : str or GasSpeciesField, optional
        Specific energy loss per unit time. Positive means cooling.
        Cooling times exclude replaced EOS rows and masked table values.
        Supply either a cooling time or a rate, or omit both.
    thermal_field : str, default "u"
        Specific thermal energy, read only with a cooling rate.

    Returns
    -------
    dict
        ``.run(sim).value`` returns physical radial_edges (kpc) and temperature_cuts (K). Other arrays
        have shape (shells, phases). The count, mass (Msol), volume (kpc³)
        and emission_measure (cm⁻³) are totals. Each particle contributes
        V = m / rho to volume and ne nH V to emission_measure. The mass_fraction
        and volume_fraction use the selected gas totals within each shell.
        The temperature (K) and entropy (keV cm²) are mass-weighted means.
        The entropy proxy uses kT ne^(-2/3) for each particle. A positive
        mass at zero electron density makes this mean undefined.

        Optional cooling_time (Gyr) averages the supplied times or the ratios
        of thermal energy to positive loss rate, weighted by mass.
        cooling_mass_fraction gives the fraction of the cell's mass included
        in that average. The rate-based measurement excludes heating and
        zero losses. Empty cells have zero totals. Means and fractions with
        zero denominator are NaN.

    See Also
    --------
    DirectionalCGM : Resolve angular variations inside shells.

    Notes
    -----
    Select gas, choose the center and unwrap periodic boundaries before
    measurement. Supply physical fields directly or use GasSpecies.field
    with explicit abundances and energy conventions.

    Examples
    --------
    For six gas elements at 1 kpc supply mass, rho, temp, ne and nH in physical units.

    >>> from pynbodyext.properties import CGMProfile
    >>> profile = CGMProfile(["0 kpc", "2 kpc"])(gas)
    >>> assert profile["count"][0, 0] == 6
    """

    signature_name = "pynbodyext.properties.CGMProfile"
    signature_version = 1

    radial_edges: Param[Any]
    temperature_cuts: Param[Any] = Param(default=(), target_units="K", kw_only=True)
    electron_field: Param[str | SimArray] = Param(default="ne", kw_only=True)
    hydrogen_field: Param[str | SimArray] = Param(default="nH", kw_only=True)
    temperature_field: Param[str | SimArray] = Param(default="temp", kw_only=True)
    cooling_time_field: Param[str | SimArray] | None = Param(default=None, kw_only=True)
    cooling_rate_field: Param[str | SimArray] | None = Param(default=None, kw_only=True)
    thermal_field: str = Param.static(default="u", kw_only=True)

    def __post_init__(self) -> None:
        freeze_axis(self, "radial_edges", preserve_inline=True, preserve_unit_dtype=True)
        freeze_axis(self, "temperature_cuts", preserve_inline=True)
        check_gas_input(self.electron_field, "ne")
        check_gas_input(self.hydrogen_field, "nH")
        _check_cooling_inputs(self.cooling_time_field, self.cooling_rate_field)
        check_gas_input(self.temperature_field, "temperature")
        if not isinstance(self.thermal_field, str) or not self.thermal_field.strip():
            raise ValueError("thermal_field must be a nonempty field name.")

    def resolve_params(self, runtime: CalcRuntime) -> dict[str, Any]:
        """Resolve circumgalactic shell edges in position units and phase boundaries in kelvin."""
        return resolve_cooling_params(runtime, super().resolve_params(runtime), self.cooling_rate_field)

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, np.ndarray]:
        """Sum gas mass, volume and emission measure by spherical shell and temperature phase."""
        return measure_cgm(sim, params, *shell_axis(params))
