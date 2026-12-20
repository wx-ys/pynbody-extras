"""Gas phase budgets and thermodynamics in concentric spherical shells."""

from typing import Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap

from pynbodyext.calculate import CalcRuntime, Param, PropertyBase

from ._gas import gas_scalar, gas_volume, resolve_shell_params, shell_axis
from .species import check_gas_input

__all__ = ["CGMProfile"]


def _ratio(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    return np.divide(numerator, denominator, out=np.full(numerator.shape, np.nan), where=denominator > 0)


def _check_cooling_inputs(time: Any, rate: Any) -> None:
    if time is not None and rate is not None:
        raise ValueError("Specify only one of cooling_time_field and cooling_rate_field.")
    if time is not None:
        check_gas_input(time, "cooling_time")
    if rate is not None:
        check_gas_input(rate, "cooling_rate")


def _cooling(sim: SimSnap, params: Any) -> tuple[np.ndarray, np.ndarray]:
    """Per-particle cooling times in Gyr and the mask contributing to their mean."""
    time = params.cooling_time_field
    if time is not None:
        # Only GasSpecies encodes nonpositive losses as missing times.
        # Stored fields must still supply one finite value per gas particle.
        keep = np.ones(len(sim), dtype=bool)
        if isinstance(time, SimArray):
            keep = ~np.isnan(np.asarray(time))
            time = time.copy()
            time[~keep] = 0.0
        return gas_scalar(sim, time, "Gyr"), keep
    loss = gas_scalar(sim, params.cooling_rate_field, "erg g^-1 Gyr^-1", signed=True)
    thermal = gas_scalar(sim, params.thermal_field, "erg g^-1")
    cooling = loss > 0
    return np.divide(thermal, loss, out=np.zeros_like(thermal), where=cooling), cooling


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
    temperature_field : str, default "temp"
        Gas temperature.
    cooling_time_field : str or GasSpeciesField, optional
        Supply nonnegative times for every particle or a GasSpecies
        cooling_time that excludes nonpositive losses.
    cooling_rate_field : str or GasSpeciesField, optional
        Specific energy loss per unit time. Positive means cooling.
        Supply either a cooling time or a rate, or omit both.
    thermal_field : str, default "u"
        Specific thermal energy, read only with a cooling rate.

    Returns
    -------
    dict
        Physical radial_edges (kpc) and temperature_cuts (K). Other arrays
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

    Notes
    -----
    Select gas, choose the center and unwrap periodic boundaries before
    measurement. Supply physical fields directly or use GasSpecies.field
    with explicit abundances and energy conventions.

    Examples
    --------
    >>> profile = CGMProfile(["0 kpc", "50 kpc", "100 kpc"], temperature_cuts=[1e5])
    >>> profile(sim.gas)["mass_fraction"][:, 1]  # doctest: +SKIP
    """

    signature_name = "pynbodyext.properties.CGMProfile"

    radial_edges: Param[Any] = Param(field_name="pos")
    temperature_cuts: Param[Any] = Param(default=(), target_units="K", kw_only=True)
    electron_field: Param[str | SimArray] = Param(default="ne", kw_only=True)
    hydrogen_field: Param[str | SimArray] = Param(default="nH", kw_only=True)
    temperature_field: str = Param.static(default="temp", kw_only=True)
    cooling_time_field: Param[str | SimArray] | None = Param(default=None, kw_only=True)
    cooling_rate_field: Param[str | SimArray] | None = Param(default=None, kw_only=True)
    thermal_field: str = Param.static(default="u", kw_only=True)

    def __post_init__(self) -> None:
        check_gas_input(self.electron_field, "ne")
        check_gas_input(self.hydrogen_field, "nH")
        _check_cooling_inputs(self.cooling_time_field, self.cooling_rate_field)
        for name in ("temperature_field", "thermal_field"):
            field = getattr(self, name)
            if not isinstance(field, str) or not field.strip():
                raise ValueError(f"{name} must be a nonempty field name.")

    def resolve_params(self, runtime: CalcRuntime) -> dict[str, Any]:
        return resolve_shell_params(runtime, super().resolve_params(runtime))

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, np.ndarray]:
        axis, edges, cuts = shell_axis(params)
        volume = gas_volume(sim)
        mass = gas_scalar(sim, "mass", "Msol")
        temperature = gas_scalar(sim, params.temperature_field, "K")
        ne = gas_scalar(sim, params.electron_field, "cm^-3")
        nh = gas_scalar(sim, params.hydrogen_field, "cm^-3")
        pos = sim["pos"]
        xyz = np.asarray(pos, dtype=float)
        if not np.isfinite(xyz).all():
            raise ValueError("Particle positions must be finite.")
        radius = np.sqrt(np.einsum("ij,ij->i", xyz, xyz))
        shells, inside = axis.assign(radius)
        phases = cuts.size + 1
        group = shells[inside] * phases + np.searchsorted(cuts, temperature[inside], side="right")
        shape = (axis.nbins, phases)
        size = axis.nbins * phases

        def total(values: np.ndarray) -> np.ndarray:
            summed = np.bincount(group, weights=values[inside], minlength=size)
            return summed.astype(float, copy=False).reshape(shape)

        masses = total(mass)
        volumes = total(volume)
        kt = temperature * units.k.in_units("keV K^-1")
        entropy = _ratio(kt, np.cbrt(ne) ** 2)
        entropy[mass == 0] = 0.0
        result = {
            "radial_edges": SimArray(edges, pos.units, sim=sim.ancestor).in_units("kpc"),
            "temperature_cuts": SimArray(cuts.copy(), "K"),
            "count": np.bincount(group, minlength=size).reshape(shape),
            "mass": SimArray(masses, "Msol"),
            "volume": SimArray(volumes, "cm^3").in_units("kpc^3"),
            "mass_fraction": _ratio(masses, masses.sum(axis=1, keepdims=True)),
            "volume_fraction": _ratio(volumes, volumes.sum(axis=1, keepdims=True)),
            "emission_measure": SimArray(total(ne * nh * volume), "cm^-3"),
            "temperature": SimArray(_ratio(total(temperature * mass), masses), "K"),
            "entropy": SimArray(_ratio(total(entropy * mass), masses), "keV cm^2"),
        }
        if params.cooling_time_field is not None or params.cooling_rate_field is not None:
            time, cooling = _cooling(sim, params)
            cooling_mass = total(mass * cooling)
            result["cooling_time"] = SimArray(_ratio(total(time * mass), cooling_mass), "Gyr")
            result["cooling_mass_fraction"] = _ratio(cooling_mass, masses)
        return result
