"""Spectroscopic-like and radiation-weighted measurements of hot gas."""

from typing import Any

import numpy as np
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap

from pynbodyext.calculate.bins._measurements._spectroscopy import inputs, measure
from pynbodyext.calculate.bins._particle_inputs import particle_inputs
from pynbodyext.calculate.bins._projection import _grid
from pynbodyext.calculate.bins.result import BinNDResult
from pynbodyext.calculate.nodes._sequences import freeze_axis
from pynbodyext.calculate.nodes.properties import PropertyBase
from pynbodyext.calculate.params.fields import Param
from pynbodyext.calculate.runtime.runtime import CalcRuntime
from pynbodyext.extensions._shared.species import check_gas_input
from pynbodyext.extensions.properties._axes import _same_frame
from pynbodyext.extensions.properties._gas import resolve_shell_params, shell_axis
from pynbodyext.util._particle_fields import shell_radii

__all__ = ["SpectroscopicTemperature"]


def _selection(sim: SimSnap, params: Any, temp: np.ndarray) -> tuple[dict[str, Any], np.ndarray, tuple[int, ...]]:
    if params.bins is not None:
        data, group = _grid(sim, particle_inputs(params.bins))
        if params.los_axis is not None and params.los_axis != data["los_axis"]:
            raise ValueError("los_axis must be perpendicular to the projection.")
        if np.size(params.temperature_cuts):
            raise ValueError("temperature_cuts require radial_edges. Select a temperature range for maps.")
        return data, group, params.bins.shape_bins

    axis, edges, cuts = shell_axis(params)
    pos = sim["pos"]
    shell, inside = axis.assign(shell_radii(sim))
    phases = cuts.size + 1
    group = np.where(inside, shell * phases + np.searchsorted(cuts, temp, side="right"), -1)
    data = {
        "radial_edges": SimArray(edges, pos.units, sim=sim.ancestor).in_units("kpc"),
        "temperature_cuts": SimArray(cuts, "K"),
        "los_axis": params.los_axis or "z",
    }
    return data, group, (axis.nbins, phases)


@PropertyBase.dataclass
class SpectroscopicTemperature(PropertyBase[dict[str, Any]]):
    """Compare temperature estimators on an explicit hot-gas selection.

    Select hot gas with mass, positive density, velocity, number densities and
    temperature. The example uses an isothermal 10^7 K plasma.

    Parameters
    ----------
    bins : BinND, optional
        Two Cartesian axes for resolved maps. Omit for spherical shells.
    min_temperature : temperature
        Inclusive lower bound, bare in K.
    max_temperature : temperature, optional
        Exclusive upper bound, bare in K.
    radial_edges : sequence, optional
        Spherical shell edges. Bare numbers use snapshot position units.
    temperature_cuts : sequence, optional
        Increasing phase boundaries in K for shells.
    los_axis : str, optional
        Velocity projection axis for shells.
    electron_field, hydrogen_field : str or field
        Physical number densities in cm^-3, default ne and nH.
    temperature_field : str, default "temp"
        Particle temperatures in K.
    xray_coefficient_field : str, optional
        Band coefficient in erg cm³/s multiplying electron and hydrogen densities.
    emissivity_field : str, optional
        Band volume emissivity in erg/s/cm³ in place of the coefficient.

    Returns
    -------
    dict
        .run(sim).value contains weights, temperatures (K) and velocity moments
        (km/s) in (x, y) bin order or (shell, phase) order.

    See Also
    --------
    GasProjection : Project intrinsic band brightness and SZ signals.

    Notes
    -----
    Supply a two-axis Cartesian grid or radial_edges for spherical shells.
    Both share the conventions of GasProjection and CGMProfile respectively.
    Shells allow optional temperature_cuts and a velocity axis (default z).
    A map uses the remaining axis. The selected temperature interval includes
    min_temperature and excludes max_temperature. Bare limits are in K.

    Supply electron and hydrogen nucleus number densities and a temperature.
    Both number densities accept field names or matching GasSpecies.field inputs.
    The spectroscopic-like weight is ne² V (kT in keV)^(-3/4) with V=m/rho.
    Choose a hot range appropriate to the approximation. The result is a
    temperature proxy in K, without any detector response or spectral fit.
    Mass and emission measure weighted temperatures are also returned.
    An optional band coefficient or volume emissivity adds the band
    luminosity and luminosity-weighted temperature.

    Velocity and population dispersion (km/s) use luminosity if requested,
    otherwise emission measure. Empty groups have zero weight, and all
    means with zero total weight are NaN.

    Examples
    --------
    Use gas at x = 0.5 and 1.5 kpc, y = 0.5 kpc, with opposite z velocities of -10
    and 10 km/s. The xy bin plan sky has edges [0, 1, 2] and [0, 1] kpc.

    >>> import numpy as np
    >>> from pynbodyext.properties import SpectroscopicTemperature
    >>> data = SpectroscopicTemperature(sky, min_temperature=1e6)(gas)
    >>> np.testing.assert_allclose(data["spectroscopic_temperature"], 1e7)
    """

    signature_name = "pynbodyext.properties.SpectroscopicTemperature"

    bins: Param[BinNDResult | None] = Param(default=None)
    min_temperature: Param[Any] = Param(target_units="K", kw_only=True)
    max_temperature: Param[Any] = Param(default=None, target_units="K", kw_only=True)
    radial_edges: Param[Any] = Param(default=None, field_name="pos", kw_only=True)
    temperature_cuts: Param[Any] = Param(default=(), target_units="K", kw_only=True)
    los_axis: str | None = Param.static(default=None, kw_only=True)
    electron_field: Param[str | SimArray] = Param(default="ne", kw_only=True)
    hydrogen_field: Param[str | SimArray] = Param(default="nH", kw_only=True)
    temperature_field: str = Param.static(default="temp", kw_only=True)
    xray_coefficient_field: str | None = Param.static(default=None, kw_only=True)
    emissivity_field: str | None = Param.static(default=None, kw_only=True)

    def __post_init__(self) -> None:
        check_gas_input(self.electron_field, "ne")
        check_gas_input(self.hydrogen_field, "nH")
        if (self.bins is None) == (self.radial_edges is None):
            raise ValueError("Specify exactly one of bins or radial_edges.")
        freeze_axis(self, "radial_edges", preserve_inline=True, preserve_unit_dtype=True)
        freeze_axis(self, "temperature_cuts", preserve_inline=True, preserve_unit_dtype=True)
        _same_frame(self.bins, "the measurement")
        if self.los_axis not in (None, "x", "y", "z"):
            raise ValueError("los_axis must be x, y or z.")
        if self.xray_coefficient_field is not None and self.emissivity_field is not None:
            raise ValueError("Specify only one X-ray field.")
        fields = [self.temperature_field]
        fields.extend(v for v in (self.xray_coefficient_field, self.emissivity_field) if v is not None)
        if any(not isinstance(f, str) or not f.strip() for f in fields):
            raise ValueError("Gas field names must be nonempty strings.")

    def resolve_params(self, runtime: CalcRuntime) -> dict[str, Any]:
        """Resolve spectroscopic shell boundaries in position units and temperature phase cuts in kelvin."""
        return resolve_shell_params(runtime, super().resolve_params(runtime))

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, Any]:
        """Measure weighted temperatures and velocity moments for selected hot gas in pixels or shells."""
        volume, temperature = inputs(sim, params)
        data, group, shape = _selection(sim, params, temperature)
        return measure(sim, params, volume, temperature, data, group, shape)
