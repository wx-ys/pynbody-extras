"""Spherical halo mass profiles, gas pressure support and cooling."""

from typing import Any

import numpy as np
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap

from pynbodyext.calculate.bins.measurements.halo import measure_equilibrium, validate_equilibrium
from pynbodyext.calculate.nodes._sequences import freeze_axis
from pynbodyext.calculate.nodes.properties import PropertyBase
from pynbodyext.calculate.params.fields import Param
from pynbodyext.calculate.runtime.runtime import CalcRuntime
from pynbodyext.extensions._shared.species import check_gas_input
from pynbodyext.extensions.properties._cgm import _check_cooling_inputs, resolve_cooling_params

__all__ = ["HaloEquilibrium"]


@PropertyBase.dataclass
class HaloEquilibrium(PropertyBase[dict[str, np.ndarray]]):
    """Compare pressure support with the gravity of all selected particles.

    Parameters
    ----------
    radial_edges : sequence or calculator
        Increasing nonnegative shell edges in position units or labelled lengths.
    cosmic_baryon_fraction : float, keyword-only
        Positive cosmic baryonic share of total matter.
    pressure_field : str, keyword-only, optional
        Thermal pressure field in physical units.
    mean_molecular_weight : float, keyword-only, optional
        Mean particle mass in proton masses.
    temperature_field : str or GasSpeciesField, keyword-only, default temp
        Gas temperature field convertible to K.
    gamma : float, keyword-only, default 1.6666666666666667
        Adiabatic index greater than one.
    thermal_field : str, keyword-only, default u
        Stored gas specific internal energy field.
    cooling_time_field : str or GasSpeciesField, keyword-only, optional
        Cooling times, exclusive with a loss rate.
    cooling_rate_field : str or GasSpeciesField, keyword-only, optional
        Specific energy loss rate, positive for cooling.
        Cooling times exclude replaced EOS rows and masked table values.

    Returns
    -------
    dict
        ``.run(sim).value`` contains enclosed_mass in Msol, baryon_retention and
        midpoint hydrostatic_mass per radial interval.

    See Also
    --------
    FreeFallProfile : Choose a separate collapse time convention.

    Notes
    -----
    Centre and unwrap the halo before measurement. Supply the cosmological
    baryon fraction explicitly. Each half-open shell uses the position
    units of the snapshot for bare radial_edges. The enclosed masses,
    baryon_fraction and baryon_retention use spheres strictly inside the
    *upper* edges. Baryons here comprise gas and stars. Retention divides
    their enclosed mass fraction by cosmic_baryon_fraction. Include all
    gravitating families in the input to infer a total mass profile.

    Gas density and pressure are weighted by particle volume m/rho. Use
    pressure_field for a supplied pressure, mean_molecular_weight for
    rho k_B T / (mu m_p), or neither for (gamma - 1) rho u. All gas fields
    must be supplied. The gradient uses centred differences at arithmetic
    shell midpoints and one-sided differences at the ends of each contiguous
    range of gas. Isolated shells have no derivative.

    At each midpoint r (radius), hydrostatic_mass is -r² dP/dr / (G rho).
    pressure_support divides it by midpoint_mass, the selected mass M(<r).
    Pressure inversions retain negative signs. The local free_fall_time
    is sqrt(2 r³ / (G M(<r))). With a supplied cooling time or specific
    energy loss rate, cooling_to_free_fall divides the mass-weighted mean
    cooling time by that time. Only positive losses count, as in CGMProfile.
    Cooling inputs accept a field name or a matching GasSpecies.field.
    Results use physical kpc, Msol and Gyr. Empty bins have zero gas mass.
    Missing gradients, zero-weight means and zero denominators yield NaN.

    Examples
    --------
    Let sim contain only stars and gas within 4 kpc, with gas rho and specific energy u.

    >>> from pynbodyext.properties import HaloEquilibrium
    >>> import numpy as np
    >>> out = HaloEquilibrium(["0 kpc", "4 kpc"], cosmic_baryon_fraction=0.16)(sim)
    >>> assert np.isclose(out["baryon_retention"][0], 6.25)
    """

    signature_name = "pynbodyext.properties.HaloEquilibrium"
    signature_version = 1

    radial_edges: Param[Any]
    cosmic_baryon_fraction: float = Param.static(kw_only=True)
    pressure_field: str | None = Param.static(default=None, kw_only=True)
    mean_molecular_weight: float | None = Param.static(default=None, kw_only=True)
    temperature_field: Param[str | SimArray] = Param(default="temp", kw_only=True)
    gamma: float = Param.static(default=5.0 / 3.0, kw_only=True)
    thermal_field: str = Param.static(default="u", kw_only=True)
    cooling_time_field: Param[str | SimArray] | None = Param(default=None, kw_only=True)
    cooling_rate_field: Param[str | SimArray] | None = Param(default=None, kw_only=True)

    def __post_init__(self) -> None:
        _check_cooling_inputs(self.cooling_time_field, self.cooling_rate_field)
        check_gas_input(self.temperature_field, "temperature")
        freeze_axis(self, "radial_edges", preserve_unit_dtype=True)
        validate_equilibrium(self)

    def resolve_params(self, runtime: CalcRuntime) -> dict[str, Any]:
        """Resolve halo equilibrium profile edges in the snapshot's position units."""
        return resolve_cooling_params(runtime, super().resolve_params(runtime), self.cooling_rate_field)

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, np.ndarray]:
        """Compare enclosed mass and baryon retention with hydrostatic mass estimates in radial intervals."""
        return measure_equilibrium(sim, params, params.radial_edges)
