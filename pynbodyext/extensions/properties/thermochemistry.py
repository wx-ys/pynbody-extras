"""Measure equilibrium gas chemistry and explicitly partition neutral hydrogen."""

from collections.abc import Mapping
from copy import deepcopy
from typing import Any

import numpy as np
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap

from pynbodyext.calculate.nodes._sequences import freeze_axis
from pynbodyext.calculate.nodes.properties import PropertyBase
from pynbodyext.calculate.params.fields import Param, record_init_value
from pynbodyext.calculate.runtime.runtime import CalcRuntime
from pynbodyext.extensions._shared.species import require_aligned
from pynbodyext.extensions.properties._gas import resolve_shell_params, shell_axis
from pynbodyext.extensions.properties._gas_composition import (
    _BUDGET_LIMIT,
    _SPECIFIC,
    _check_fraction_source,
    _composition,
    _SpeciesFields,
)
from pynbodyext.extensions.properties._thermochemistry import (
    check_composition,
    empty_outputs,
    equilibrium_output,
    gas_mass,
    hydrogen_fields,
    metal_budget,
    read_value,
    species_units,
)
from pynbodyext.kernels.abundance import ATOMIC_MASSES
from pynbodyext.kernels.ionization import HYDROGEN, SPECIAL, ion_stage
from pynbodyext.kernels.thermochemistry import (
    PC_CM,
    UV_BACKGROUNDS,
    ionized_fraction,
    molecular_column,
    molecular_density,
    species_mass,
)
from pynbodyext.products.ionization import _inline_grid, _validate
from pynbodyext.util._integers import check_integer
from pynbodyext.util._particle_fields import check_field_names, gas_scalar, mass_fraction, shell_radii
from pynbodyext.util.arrays import scalar_in_units

__all__ = ["HydrogenPartition", "IonizationEquilibrium", "SpeciesBudget"]

_Fraction = float | str | tuple[str, int]


def _freeze_table(model: Any) -> None:
    """Keep all inline grid values replayable beyond the default array digest threshold."""
    table = model.table
    _validate(table)
    table = _inline_grid(table) if table["format"] == "inline" else deepcopy(table)
    model.table = table
    recipe = dict(table)
    recipe["axes"] = tuple((k, tuple(map(float, a))) for k, a in table["axes"])
    if "data" in table:
        recipe["data"] = table["data"].tolist()
    record_init_value(model, "table", recipe)


def _check_thermal(p: Any) -> None:
    for name in (p.temperature_field, p.thermal_field, p.thermal_units, p.electron_abundance, p.star_forming_field):
        if name is not None:
            check_field_names(name)
    if p.thermal_units is not None and p.thermal_field is None:
        raise ValueError("thermal_units requires thermal_field.")
    if p.temperature_field is None:
        if p.thermal_field is None or p.electron_abundance is None:
            raise ValueError("Converting internal energy requires thermal_field and electron_abundance.")
    elif p.electron_abundance is not None:
        raise ValueError("A temperature input does not use an electron_abundance field.")
    if p.eos_temperature is not None:
        if p.star_forming_field is None or scalar_in_units(p.eos_temperature, "K", "eos_temperature") <= 0:
            raise ValueError("Supply star_forming_field and a positive eos_temperature.")


def _check_input(value: Any, unit: str, name: str, *, positive: bool = False, signed: bool = False) -> None:
    if isinstance(value, str):
        check_field_names(value)
    elif value is not None:
        number = scalar_in_units(value, unit, name)
        if (positive and number <= 0) or (not signed and number < 0):
            raise ValueError(f"Invalid {name}.")


def _check_analytic(p: Any) -> None:
    if p.elements or p.coordinates or p.atomic_masses or p.metallicity is not None or p.bounds != "raise":
        raise ValueError("Element, extra coordinate, metallicity and bounds options require a table.")
    if p.shielding not in ("none", "rahmati13", "rahmati13_z0"):
        raise ValueError("Unknown self-shielding prescription.")
    if p.background is not None:
        if p.background not in UV_BACKGROUNDS or p.photo_rate is not None or p.cross_section is not None:
            raise ValueError("Use a named background or an explicit photo_rate and cross_section.")
    elif p.redshift is not None:
        raise ValueError("A redshift requires a named background or a table with a z axis.")
    if p.shielding == "rahmati13_z0" and p.background != "HM01":
        raise ValueError("The z=0 fit is calibrated for the HM01 background.")
    if p.shielding == "rahmati13" and p.background is None:
        if p.photo_rate is None or p.cross_section is None:
            raise ValueError("Rahmati shielding needs a background or photo_rate and cross_section.")
        if scalar_in_units(p.cross_section, "cm^2", "cross_section") <= 0:
            raise ValueError("cross_section must be positive.")
    elif p.cross_section is not None:
        raise ValueError("cross_section only applies to a custom shielded background.")
    _check_input(p.photo_rate, "s^-1", "photo_rate")
    _check_input(p.local_rate, "s^-1", "local_rate")
    _check_input(p.heat_per_ionization, "eV", "heat_per_ionization")


def _check_table_inputs(p: Any) -> None:
    if p.shielding != "none" or any(
        x is not None for x in (p.background, p.photo_rate, p.local_rate, p.cross_section, p.heat_per_ionization)
    ):
        raise ValueError("An equilibrium table owns the radiation and shielding model.")
    if p.bounds not in ("raise", "clip", "nan"):
        raise ValueError("Unknown table bounds policy.")
    _freeze_table(p)
    axes = {name.removeprefix("log_") for name, _ in p.table["axes"]}
    if ("Z" in axes) != (p.metallicity is not None):
        raise ValueError("Specify metallicity exactly when the table has a Z axis.")
    if p.metallicity is not None:
        _check_fraction_source(p.metallicity)
    if "z" not in axes and p.redshift is not None:
        raise ValueError("This table has no redshift axis.")
    if set(p.coordinates) != set(p.table["extra_units"]):
        raise ValueError("Supply coordinates for all additional axes.")
    for key, unit in p.table["extra_units"].items():
        _check_input(p.coordinates[key], unit, key, signed=True)
    names = {ion_stage(k)[0] for k in p.table["fields"] if k not in SPECIAL and k not in HYDROGEN}
    if set(p.elements) - names or set(p.atomic_masses) - set(p.elements):
        raise ValueError("Supply gas-phase mass fractions and atomic masses only for selected elements.")
    for element, src in p.elements.items():
        _check_fraction_source(src)
        mass = p.atomic_masses.get(element, ATOMIC_MASSES.get(element))
        if mass is None or scalar_in_units(mass, None, "atomic mass in u") <= 0:
            raise ValueError(f"Supply a positive atomic mass in u for {element}.")


@PropertyBase.dataclass
class IonizationEquilibrium(_SpeciesFields, PropertyBase[dict[str, np.ndarray]]):
    """Compute equilibrium gas ions from a pure-hydrogen balance or a multi-ion grid.

    Give positive physical density, a hydrogen mass fraction and a kinetic
    temperature or specific internal energy. Results follow sim.gas order,
    including repeated indices. No field is written to the snapshot.

    Parameters
    ----------
    hydrogen_fraction : float, str or tuple
        Hydrogen mass per gas mass, a field, or (element field, zero-based column).
    table : mapping, optional
        Explicit ionization_table or load_ionization_table recipe. Omit for pure H.
    elements : mapping, optional
        Gas-phase mass fractions by element, using the hydrogen_fraction syntax.
        Omit an element to get only its ion fractions.
    atomic_masses : mapping, optional
        Positive masses in u overriding the standard abundance scale.
    metallicity : float, str or tuple, optional
        Metal mass fraction for a grid with a Z axis.
    solar_metallicity : float, default 0.0134
        Solar metal mass fraction defining Z on this grid.
    coordinates : mapping, optional
        Extra axes mapped to fields or constants in declared units.
    redshift : float, optional
        Physical redshift. Otherwise use the snapshot scale factor or redshift.
    background : {"HM01", "HM12", "FG09"}, optional
        Incident background for the analytic calculation over redshift 0–5.
    photo_rate : str or float, optional
        Incident photoionization rate in s^-1 or field, instead of a named background.
    local_rate : str or float, optional
        Additional local rate in s^-1 after attenuation.
    heat_per_ionization : str or float, optional
        Mean deposited heat per H photoionization in eV, or a field. Enables
        optically thin atomic cooling and photoheating for the pure-H balance.
        Use zero for purely collisional cooling.
    shielding : {"none", "rahmati13", "rahmati13_z0"}, default "none"
        Background attenuation. The general fit is calibrated at z=1–5.
        The separate low-redshift fit requires HM01 at z=0.
    cross_section : float, optional
        Spectrum-averaged cross section in cm² for shielding a custom photo_rate.
    density_field : str, default "rho"
        Gas density field.
    density_units : str, optional
        Physical unit for unlabelled density only.
    mass_field : str or None, default "mass"
        Physical particle mass. None omits particle masses from the result.
    temperature_field : str or None, default "temp"
        Stored kinetic temperature. Set None to convert specific internal energy.
    thermal_field : str, optional
        Specific thermal energy field, also used to derive cooling time from net loss.
    thermal_units : str, optional
        Physical unit for unlabelled specific energy.
    electron_abundance : str, optional
        Input electrons per H nucleus only for the temperature conversion.
    star_forming_field : str, optional
        Positive values flag an effective equation of state. Flagged rows require
        an explicit temperature replacement.
    eos_temperature : float, optional
        Replacement temperature in K on flagged rows only.
    bounds : {"raise", "clip", "nan"}, default "raise"
        Policy for samples outside a grid. Nonphysical coordinates always fail.
    batch_size : int, default 65536
        Maximum points per batch for all table channels together.

    Returns
    -------
    dict
        One-dimensional arrays including nH (cm^-3), XH, temperature (K),
        valid and eos_replaced. For ion i, fi is its gas-phase element
        fraction, Xi its mass per gas mass, ni its number density (cm^-3)
        and mi its mass (Msol). H2 counts nuclei in f and molecules in n.
        Conditional outputs include electron_abundance, ne, photo_rate,
        radiative_cooling and radiative_heating, signed cooling_rate and
        net heating_rate (erg/g/s), and cooling_time (Gyr, NaN for no loss or
        replaced effective temperatures). The analytic model also returns
        hydrogen_relaxation_time in Gyr, infinite for zero restoring slope.

    See Also
    --------
    HydrogenPartition : Split a closed atomic hydrogen solution into H I and H₂.
    GasSpecies : Convert explicitly supplied abundances and signed rates.

    Notes
    -----
    With no table, assume Case A and ne = nHII. Zero incident and local rates
    give collisional equilibrium. The ideal monatomic energy conversion
    assigns the non-H mass to He. Use the field selector to share results
    between consumers. A table already specifies all radiation and shielding.
    The relaxation time describes small perturbations at fixed density,
    temperature and incident rates, allowing the electron density to respond.
    This instantaneous calculation has no ionization history.

    References
    ----------
    Rahmati et al. (2013), Table 2, equations 13–14, Tables A1–A2 and Appendix A2.
    Katz et al. (1996), Table 1, and Hui & Gnedin (1997), Appendix A.

    Examples
    --------
    >>> import numpy as np, pynbody
    >>> from pynbody.array import SimArray
    >>> from pynbodyext.properties import IonizationEquilibrium
    >>> gas = pynbody.new(gas=1)
    >>> gas["rho"] = SimArray([1e-26], "g cm^-3")
    >>> gas["temp"] = SimArray([1e4], "K")
    >>> model = IonizationEquilibrium(0.75, photo_rate=1e-13, mass_field=None)
    >>> out = model(gas)
    >>> np.testing.assert_allclose(out["nHI"] + out["nHII"], out["nH"])
    """

    signature_name = "pynbodyext.properties.IonizationEquilibrium"

    hydrogen_fraction: _Fraction
    table: Mapping[str, Any] | None = Param.static(default=None, kw_only=True)
    elements: Mapping[str, _Fraction] | None = Param.static(default=None, kw_only=True)
    atomic_masses: Mapping[str, float] | None = Param.static(default=None, kw_only=True)
    metallicity: _Fraction | None = Param.static(default=None, kw_only=True)
    solar_metallicity: float = Param.static(default=0.0134, kw_only=True)
    coordinates: Mapping[str, float | str] | None = Param.static(default=None, kw_only=True)
    redshift: float | None = Param.static(default=None, kw_only=True)
    background: str | None = Param.static(default=None, kw_only=True)
    photo_rate: float | str | None = Param.static(default=None, kw_only=True)
    local_rate: float | str | None = Param.static(default=None, kw_only=True)
    heat_per_ionization: float | str | None = Param.static(default=None, kw_only=True)
    shielding: str = Param.static(default="none", kw_only=True)
    cross_section: float | None = Param.static(default=None, kw_only=True)
    density_field: str = Param.static(default="rho", kw_only=True)
    density_units: str | None = Param.static(default=None, kw_only=True)
    mass_field: str | None = Param.static(default="mass", kw_only=True)
    temperature_field: str | None = Param.static(default="temp", kw_only=True)
    thermal_field: str | None = Param.static(default=None, kw_only=True)
    thermal_units: str | None = Param.static(default=None, kw_only=True)
    electron_abundance: str | None = Param.static(default=None, kw_only=True)
    star_forming_field: str | None = Param.static(default=None, kw_only=True)
    eos_temperature: float | None = Param.static(default=None, kw_only=True)
    bounds: str = Param.static(default="raise", kw_only=True)
    batch_size: int = Param.static(default=65536, kw_only=True)

    def __post_init__(self) -> None:
        check_composition(self)
        _check_thermal(self)
        check_integer(self.batch_size, "batch_size")
        if not 0 < scalar_in_units(self.solar_metallicity, None, "solar_metallicity") <= 1:
            raise ValueError("solar_metallicity must be a positive mass fraction.")
        for key in ("elements", "atomic_masses", "coordinates"):
            source = getattr(self, key)
            if source is not None and not isinstance(source, Mapping):
                raise ValueError(f"{key} must be a mapping.")
            frozen = deepcopy(dict(source or {}))
            setattr(self, key, frozen)
            record_init_value(self, key, frozen or None)
        if self.table is None:
            _check_analytic(self)
        else:
            _check_table_inputs(self)

    def _output_units(self) -> dict[str, str]:
        names = ("HI", "HII", "electron_abundance") if self.table is None else self.table["fields"]
        if self.heat_per_ionization is not None:
            names = (*names, "cooling", "heating")
        result = species_units(names, self.mass_field is not None, self.elements)
        result.update(temperature="K", valid="bool", eos_replaced="bool")
        if self.table is None:
            result["photo_rate"] = "s^-1"
            result["hydrogen_relaxation_time"] = "Gyr"
        if "electron_abundance" in names:
            result.update(electron_abundance="1", ne="cm^-3")
        for key in ("cooling", "heating"):
            if key in names:
                result["radiative_" + key] = _SPECIFIC
        if "cooling" in names and "heating" in names:
            result.update(cooling_rate=_SPECIFIC, heating_rate=_SPECIFIC)
            if self.thermal_field is not None:
                result["cooling_time"] = "Gyr"
        return result

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, np.ndarray]:
        """Evaluate the requested channels on this gas selection."""
        gas = sim.gas
        if not len(gas):
            return empty_outputs(self._output_units())
        return equilibrium_output(gas, params, *_composition(gas, params))


@PropertyBase.dataclass
class HydrogenPartition(_SpeciesFields, PropertyBase[dict[str, np.ndarray]]):
    """Split neutral gas into atomic and molecular hydrogen while conserving hydrogen nuclei.

    Parameters
    ----------
    neutral : str or IonizationEquilibrium
        Stored fraction of H nuclei or a closed atomic equilibrium solution.
    hydrogen_fraction : float, str or tuple, optional
        Total hydrogen mass fraction, field or (table, column) for a stored neutral field.
    neutral_basis : {"total", "atomic"}, default "total"
        Total neutral nuclei include molecules. Atomic-only input requires a
        separate stored molecular fraction.
    molecular : {"none", "stored", "gk11", "gd14", "polzin24"}, default "none"
        Assign no molecules, use supplied H₂, or estimate the molecular share.
    molecular_fraction : str, optional
        Stored 2 nH2 / nH for molecular="stored", relative to all H nuclei.
    column : float or str, optional
        Neutral nuclei per cm², excluding helium, for the column fits.
    length : float or str, optional
        Alternative path length in pc. Multiply by local neutral nuclei density.
    resolution : float or str, optional
        Cell or pixel size in pc, required by gd14.
    metallicity : float, str or tuple, optional
        Absolute metal mass fraction. Column fits use a linear dust scaling.
        The volumetric polzin24 fit uses solar metallicity 0.0199.
    dust_ratio : float or str, optional
        Dust-to-gas ratio relative to the Milky Way for the column fits.
        Supply this or metallicity.
    radiation : float or str, optional
        Incident ultraviolet field relative to the Milky Way near 1000 Å.
    density_field : str, default "rho"
        Mass density field for stored fractions.
    density_units : str, optional
        Physical density unit for unlabelled values.
    mass_field : str or None, default "mass"
        Physical gas mass for stored fractions. None omits particle masses.

    Returns
    -------
    dict
        Arrays in gas order. The prefixes f, X, n, m denote fractions of
        H nuclei, fractions of gas mass, number densities (cm^-3) and
        particle masses (Msol). Neutral counts all neutral nuclei, HI counts
        atoms, HII counts protons, nH2 counts molecules. Also returns valid.

    See Also
    --------
    IonizationEquilibrium : Recompute a neutral fraction and electron density.
    SpeciesBudget : Sum masses in a selection or in spherical shells.

    Notes
    -----
    Use nH = nHI + nHII + 2 nH2. The column variants follow Diemer et al.
    (2018), Appendix C, with dust scaled by metallicity / 0.0134 unless supplied.
    The dense gas variant applies Polzin et al. (2024), equations 1–8, to
    the total hydrogen nuclei density. All three use the molecular share of neutral
    nuclei. Dust-free gas receives zero molecules in these prescriptions.
    A joint molecular table already supplies the final partition.

    Examples
    --------
    >>> import numpy as np, pynbody
    >>> from pynbody.array import SimArray
    >>> from pynbodyext.properties import HydrogenPartition
    >>> gas = pynbody.new(gas=1)
    >>> gas["rho"] = SimArray([1e-24], "g cm^-3")
    >>> gas["neutral"] = np.array([0.6])
    >>> gas["mol"] = np.array([0.2])
    >>> model = HydrogenPartition(
    ...     "neutral", hydrogen_fraction=0.7, molecular="stored", molecular_fraction="mol", mass_field=None
    ... )
    >>> np.testing.assert_allclose(model(gas)["fHI"], 0.4)
    """

    signature_name = "pynbodyext.properties.HydrogenPartition"

    neutral: Param[str | dict[str, np.ndarray]]
    hydrogen_fraction: _Fraction | None = Param.static(default=None, kw_only=True)
    neutral_basis: str = Param.static(default="total", kw_only=True)
    molecular: str = Param.static(default="none", kw_only=True)
    molecular_fraction: str | None = Param.static(default=None, kw_only=True)
    column: float | str | None = Param.static(default=None, kw_only=True)
    length: float | str | None = Param.static(default=None, kw_only=True)
    resolution: float | str | None = Param.static(default=None, kw_only=True)
    metallicity: _Fraction | None = Param.static(default=None, kw_only=True)
    dust_ratio: float | str | None = Param.static(default=None, kw_only=True)
    radiation: float | str | None = Param.static(default=None, kw_only=True)
    density_field: str = Param.static(default="rho", kw_only=True)
    density_units: str | None = Param.static(default=None, kw_only=True)
    mass_field: str | None = Param.static(default="mass", kw_only=True)

    def __post_init__(self) -> None:
        if isinstance(self.neutral, IonizationEquilibrium):
            require_aligned(self.neutral)
            outputs = self.neutral._output_units()
            if "fH2" in outputs:
                raise ValueError("A joint molecular solution cannot be partitioned twice.")
            if "fNeutral" not in outputs:
                raise ValueError("The upstream model must supply a closed hydrogen group.")
            if (
                self.hydrogen_fraction is not None
                or self.neutral_basis != "total"
                or self.density_field != "rho"
                or self.mass_field != "mass"
                or self.density_units is not None
            ):
                raise ValueError("Use the composition, mass and density from the upstream equilibrium.")
        else:
            if not isinstance(self.neutral, str):
                raise ValueError("Supply a stored neutral field or IonizationEquilibrium.")
            check_field_names(self.neutral)
            check_composition(self)
            if self.neutral_basis not in ("total", "atomic") or (
                self.neutral_basis == "atomic" and self.molecular != "stored"
            ):
                raise ValueError("Atomic-only neutral input requires a stored molecular fraction.")
        if self.molecular not in ("none", "stored", "gk11", "gd14", "polzin24"):
            raise ValueError("Unknown molecular prescription.")
        if (self.molecular == "stored") != (self.molecular_fraction is not None):
            raise ValueError("A stored molecular_fraction is exclusive to the stored prescription.")
        if self.molecular_fraction is not None:
            check_field_names(self.molecular_fraction)
        if self.metallicity is not None:
            _check_fraction_source(self.metallicity)
        if (self.molecular == "gd14") != (self.resolution is not None):
            raise ValueError("Supply resolution for gd14 only.")
        if self.molecular in ("none", "stored"):
            if any(
                x is not None for x in (self.dust_ratio, self.metallicity, self.radiation, self.column, self.length)
            ):
                raise ValueError("Stored or absent molecules do not use model parameters.")
        elif self.radiation is None:
            raise ValueError("Specify the incident radiation scale.")
        elif self.molecular == "polzin24":
            if self.metallicity is None or any(x is not None for x in (self.dust_ratio, self.column, self.length)):
                raise ValueError("The volumetric fit requires metallicity and radiation only.")
        elif (self.column is None) == (self.length is None) or (self.dust_ratio is None) == (self.metallicity is None):
            raise ValueError("Choose column or length and dust_ratio or metallicity.")
        _check_input(self.column, "cm^-2", "column")
        _check_input(self.length, "pc", "length", positive=True)
        _check_input(self.resolution, "pc", "resolution", positive=True)
        _check_input(self.dust_ratio, "1", "dust_ratio")
        _check_input(self.radiation, "1", "radiation")

    def _output_units(self) -> dict[str, str]:
        source = self.neutral if isinstance(self.neutral, IonizationEquilibrium) else self
        return species_units(HYDROGEN, source.mass_field is not None, {}) | {"valid": "bool"}

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, np.ndarray]:
        """Split only the neutral constituent and preserve the input ionized fraction."""
        gas = sim.gas
        if not len(gas):
            return empty_outputs(self._output_units())
        p = params
        if isinstance(p.neutral, str):
            _, x, nh = _composition(gas, p)
            mass = gas_mass(gas, p.mass_field)
            mh = None if mass is None else species_mass(mass, x)
            neutral = mass_fraction(gas, p.neutral, "Neutral hydrogen")
            valid = np.ones(len(gas), dtype=bool)
            ionized = ionized_fraction(neutral)
        else:
            src = p.neutral
            x, nh, neutral, ionized = (np.asarray(src[k]) for k in ("XH", "nH", "fNeutral", "fHII"))
            mh = np.asarray(src["mH"]) if "mH" in src else None
            valid = src["valid"].copy()
        if p.molecular == "stored":
            h2 = mass_fraction(gas, p.molecular_fraction, "Molecular hydrogen")
            if p.neutral_basis == "atomic":
                atomic = neutral
                total = atomic + h2
                if np.any(total > _BUDGET_LIMIT):
                    raise ValueError("Atomic and molecular fractions exceed the hydrogen budget.")
                scale = np.maximum(total, 1)
                atomic, h2 = atomic / scale, h2 / scale
                ionized = np.maximum(1 - total, 0)
            else:
                if np.any(h2 > neutral * _BUDGET_LIMIT):
                    raise ValueError("Molecular fraction exceeds the neutral hydrogen budget.")
                h2 = np.minimum(h2, neutral)
                atomic = neutral - h2
        elif p.molecular == "none":
            atomic, h2 = neutral, neutral * 0
        else:
            atomic_share, molecular_share = _neutral_shares(gas, p, x, nh, neutral)
            # Keep the smaller population from the fit. Obtain the larger
            # by subtraction so the split closes without cancelling a trace.
            minor = neutral * np.minimum(atomic_share, molecular_share)
            major = neutral - minor
            atomic = np.where(atomic_share < molecular_share, minor, major)
            h2 = np.where(atomic_share < molecular_share, major, minor)
        data = hydrogen_fields(x, nh, mh, {"HI": atomic, "HII": ionized, "H2": h2})
        data["valid"] = valid
        return data


def _neutral_shares(
    gas: SimSnap, p: Any, x: np.ndarray, nh: np.ndarray, neutral: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    radiation = read_value(gas, p.radiation, "1", "radiation")
    if p.dust_ratio is None:
        metals = metal_budget(gas, p.metallicity, x, {})
        assert metals is not None
        if p.molecular == "polzin24":
            return molecular_density(nh, metals, radiation)
        dust = metals / 0.0134
    else:
        dust = read_value(gas, p.dust_ratio, "1", "dust_ratio")
    column = (
        read_value(gas, p.column, "cm^-2", "column")
        if p.column is not None
        else read_value(gas, p.length, "pc", "length", positive=True) * PC_CM * nh * neutral
    )
    resolution = read_value(gas, p.resolution, "pc", "resolution", positive=True) if p.resolution is not None else None
    return molecular_column(column, dust, radiation, resolution)


@PropertyBase.dataclass
class SpeciesBudget(PropertyBase[dict[str, SimArray]]):
    """Sum each available gas species mass in the selection or in spherical shells.

    Parameters
    ----------
    species : IonizationEquilibrium or HydrogenPartition
        Unfiltered upstream gas measurement with particle masses.
    radial_edges : sequence or calculator, optional
        Increasing nonnegative shell edges in position units for bare values.
        Omit to measure the integrated budget without positions.

    Returns
    -------
    dict
        Scalars or shell arrays in Msol keyed by the upstream mass names.
        Profiles also include radial_edges in kpc. Empty sums are zero.

    See Also
    --------
    RadialTransport : Weight species by their radial velocities.

    Notes
    -----
    Use half-open shells about the current origin. Preserve repeated gas
    indices. Neutral and total hydrogen are overlapping subtotals.

    Examples
    --------
    For gas with physical mass, density and kinetic temperature, check closure.

    >>> import numpy as np
    >>> from pynbodyext.properties import IonizationEquilibrium, SpeciesBudget
    >>> total = SpeciesBudget(IonizationEquilibrium(0.75))(gas)
    >>> np.testing.assert_allclose(total["mHI"] + total["mHII"], total["mH"])
    """

    signature_name = "pynbodyext.properties.SpeciesBudget"
    signature_version = 1

    species: Param[dict[str, np.ndarray]]
    radial_edges: Param[Any] = Param(default=None)

    def __post_init__(self) -> None:
        if (
            not isinstance(self.species, (IonizationEquilibrium, HydrogenPartition))
            or "mH" not in self.species._output_units()
        ):
            raise ValueError("Supply a gas species model with mass_field enabled.")
        require_aligned(self.species)
        if self.radial_edges is not None:
            freeze_axis(self, "radial_edges", preserve_inline=True, preserve_unit_dtype=True)

    def resolve_params(self, runtime: CalcRuntime) -> dict[str, Any]:
        """Convert profile edges only when a radial profile is requested."""
        values = super().resolve_params(runtime)
        return values if self.radial_edges is None else resolve_shell_params(runtime, values)

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, SimArray]:
        """Sum each disjoint state and its reported subtotals independently."""
        gas = sim.gas
        result: dict[str, SimArray] = {}
        if params.radial_edges is not None:
            axis, edges, _ = shell_axis(params)
            labels, inside = axis.assign(shell_radii(gas))
            result["radial_edges"] = SimArray(edges, sim["pos"].units, sim=sim.ancestor).in_units("kpc")
        for name, column in params.species.items():
            if not name.startswith("m"):
                continue
            weights = gas_scalar(gas, column, "Msol", role=name)
            if params.radial_edges is None:
                result[name] = SimArray(weights.sum(), "Msol")
            else:
                result[name] = SimArray(
                    np.bincount(labels[inside], weights=weights[inside], minlength=axis.nbins), "Msol"
                )
        return result
