"""Gas-order input resolution and unit conversions for equilibrium and hydrogen partition."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.extensions.properties._gas_composition import (
    _BUDGET_LIMIT,
    _SPECIFIC,
    _check_fraction_source,
    _net_rates,
    _physical_field,
    _specific_rate,
)
from pynbodyext.kernels.abundance import ATOMIC_MASSES
from pynbodyext.kernels.ionization import HYDROGEN, SPECIAL, ion_stage
from pynbodyext.kernels.thermochemistry import (
    attenuate,
    background_rate,
    hydrogen_balance,
    ideal_temperature,
    species_density,
    species_mass,
)
from pynbodyext.products.ionization import interpolate_ionization
from pynbodyext.util._particle_fields import check_field_names, gas_scalar, mass_fraction, stored_field
from pynbodyext.util.arrays import scalar_in_units

if TYPE_CHECKING:
    from pynbody.snapshot import SimSnap

_ATOMIC_UNIT_G = 1.66053906660e-24
_ABUNDANCE_UNITS = {"nH": "cm^-3", "XH": "1"}


def check_composition(params: Any) -> None:
    _check_fraction_source(params.hydrogen_fraction)
    check_field_names(params.density_field)
    for key in (params.density_units, params.mass_field):
        if key is not None:
            check_field_names(key)


def stored_gas_scalar(gas: SimSnap, field: str, unit: str, *, positive: bool = False) -> np.ndarray | None:
    """Read a supplied gas column without enabling or accepting cached derivations."""
    try:
        values = stored_field(gas, field)
    except KeyError:
        return None
    return gas_scalar(gas, values, unit, role=field, positive=positive)


def read_value(
    gas: SimSnap, value: Any, target: str, name: str, *, positive: bool = False, signed: bool = False
) -> np.ndarray:
    """Resolve a field or an explicitly scaled constant, never an unaligned array."""
    if isinstance(value, str):
        return gas_scalar(gas, value, target, role=name, positive=positive, signed=signed)
    number = scalar_in_units(value, target, name, **gas.conversion_context())
    if (positive and number <= 0) or (not signed and number < 0):
        raise ValueError(f"Invalid {name}.")
    return np.full(len(gas), number)


def gas_mass(gas: SimSnap, field: str | None) -> np.ndarray | None:
    return gas_scalar(gas, field, "Msol") if field is not None else None


def _redshift(gas: SimSnap, params: Any) -> float:
    if params.redshift is not None:
        value = params.redshift
    elif "a" in gas.properties:
        a = scalar_in_units(gas.properties["a"], "1", "scale factor")
        if a <= 0:
            raise ValueError("The scale factor must be positive.")
        value = 1 / a - 1
        # A rounded scale factor can place an endpoint one ulp outside
        # the background domain. Do not relax explicit redshift inputs.
        if -4 * np.spacing(1.0) <= value < 0:
            value = 0.0
        if params.background is not None and 5 < value <= 5 + 4 * np.spacing(5.0):
            value = 5.0
    elif "z" in gas.properties:
        value = gas.properties["z"]
    else:
        raise ValueError("Specify redshift or provide a snapshot scale factor.")
    z = scalar_in_units(value, "1", "redshift")
    if z < 0:
        raise ValueError("The redshift must be nonnegative.")
    return z


def gas_temperature(gas: SimSnap, p: Any, x: np.ndarray) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    energy = None
    if p.temperature_field is None:
        raw = _physical_field(gas, p.thermal_field, p.thermal_units)
        energy = gas_scalar(gas, raw, "erg g^-1", role=p.thermal_field)
        electrons = gas_scalar(gas, p.electron_abundance, "1")
        t = ideal_temperature(energy, x, electrons)
    else:
        t = gas_scalar(gas, p.temperature_field, "K")
    flagged = np.zeros(len(gas), dtype=bool)
    if p.star_forming_field is not None:
        marker = stored_field(gas, p.star_forming_field)
        target = marker.units if units.has_unit(marker) else "1"
        if marker.dtype.kind == "b" and marker.shape == (len(gas),):
            flagged = np.array(marker, dtype=bool)
        else:
            flagged = gas_scalar(gas, marker, target, role=p.star_forming_field) > 0
        if flagged.any():
            if p.eos_temperature is None:
                raise ValueError("Specify eos_temperature or exclude star-forming gas.")
            t = np.where(flagged, scalar_in_units(p.eos_temperature, "K", "eos_temperature"), t)
    if np.any(t <= 0) or not np.isfinite(t).all():
        raise ValueError("Kinetic temperatures must be positive and finite.")
    return t, energy, flagged


def metal_budget(
    gas: SimSnap, source: Any, hydrogen: np.ndarray, abundances: dict[str, np.ndarray]
) -> np.ndarray | None:
    """Account for He separately and keep the gas-phase metal sum within total Z."""
    metal = sum(v for element, v in abundances.items() if element != "He")
    total = None
    if source is not None:
        total = mass_fraction(gas, source, "Metal")
        if np.any(metal > total * _BUDGET_LIMIT):
            raise ValueError("Gas-phase element masses exceed the metal budget.")
    if np.any(hydrogen + abundances.get("He", 0.0) + (metal if total is None else total) > _BUDGET_LIMIT):
        raise ValueError("Element masses exceed the gas mass budget.")
    return total


def equilibrium_fractions(
    gas: SimSnap, p: Any, nh: np.ndarray, t: np.ndarray, metallicity: np.ndarray | None
) -> dict[str, np.ndarray]:
    if p.table is not None:
        coords: dict[str, Any] = {"T": t}
        for key, _ in p.table["axes"]:
            name = key.removeprefix("log_")
            if name == "nH":
                coords[name] = nh
            elif name == "z":
                coords[name] = _redshift(gas, p)
            elif name == "Z" and metallicity is not None:
                coords[name] = metallicity / p.solar_metallicity
        for name, unit in p.table["extra_units"].items():
            coords[name] = read_value(gas, p.coordinates[name], unit, name, signed=True)
        return interpolate_ionization(p.table, bounds=p.bounds, batch_size=p.batch_size, **coords)

    if p.background is not None:
        z = _redshift(gas, p)
        if p.shielding == "rahmati13_z0" and not np.isclose(z, 0, rtol=0, atol=1e-8):
            raise ValueError("The z=0 fit requires redshift zero.")
        rate, cross = background_rate(p.background, z)
        photo = np.full(len(gas), rate)
    else:
        cross = scalar_in_units(p.cross_section, "cm^2", "cross_section") if p.cross_section is not None else 0.0
        photo = read_value(gas, 0 if p.photo_rate is None else p.photo_rate, "s^-1", "photo_rate")
    if p.shielding != "none":
        photo = attenuate(nh, t, photo, cross, z0=p.shielding == "rahmati13_z0")
    if p.local_rate is not None:
        photo = photo + read_value(gas, p.local_rate, "s^-1", "local_rate")
    heat = p.heat_per_ionization
    if heat is not None:
        heat = read_value(gas, heat, "eV", "heat_per_ionization")
    return hydrogen_balance(nh, t, photo, heat) | {"valid": np.ones(len(gas), dtype=bool)}


def species_units(names: tuple[str, ...], mass: bool, elements: Any) -> dict[str, str]:
    """All physically available output keys, also used for empty selections."""
    result = dict(_ABUNDANCE_UNITS)
    if mass:
        result["mH"] = "Msol"
    if "HI" in names and "HII" in names:
        names = (*names, "Neutral")
    for name in names:
        if name in SPECIAL:
            continue
        result["f" + name] = "1"
        if name in (*HYDROGEN, "Neutral") or ion_stage(name)[0] in elements:
            result["X" + name] = "1"
            result["n" + name] = "cm^-3"
            if mass:
                result["m" + name] = "Msol"
    return result


def empty_outputs(schema: dict[str, str]) -> dict[str, np.ndarray]:
    return {k: np.empty(0, dtype=bool) if u == "bool" else SimArray([], u) for k, u in schema.items()}


def hydrogen_fields(
    x: np.ndarray, nh: np.ndarray, mh: np.ndarray | None, fractions: dict[str, np.ndarray]
) -> dict[str, np.ndarray]:
    data = {"nH": SimArray(nh, "cm^-3"), "XH": SimArray(x, "1")}
    if mh is not None:
        data["mH"] = SimArray(mh, "Msol")
    group = {k: fractions[k] for k in HYDROGEN if k in fractions}
    if "HI" in group and "HII" in group:
        group["Neutral"] = np.minimum(group["HI"] + group.get("H2", 0.0), 1)
    for key, f in group.items():
        data["f" + key] = SimArray(f, "1")
        data["X" + key] = SimArray(x * f, "1")
        data["n" + key] = SimArray(species_density("n" + key, nh, f), "cm^-3")
        if mh is not None:
            data["m" + key] = SimArray(species_mass(mh, f), "Msol")
    return data


def equilibrium_output(gas: SimSnap, p: Any, rho: np.ndarray, x: np.ndarray, nh: np.ndarray) -> dict[str, np.ndarray]:
    if np.any(nh <= 0):
        raise ValueError("Equilibrium requires positive hydrogen density.")
    t, energy, flagged = gas_temperature(gas, p, x)
    abundances = {e: mass_fraction(gas, src, e) for e, src in p.elements.items()}
    metallicity = metal_budget(gas, p.metallicity, x, abundances)
    channels = equilibrium_fractions(gas, p, nh, t, metallicity)
    mass = gas_mass(gas, p.mass_field)
    data = hydrogen_fields(x, nh, None if mass is None else species_mass(mass, x), channels)
    data.update(temperature=SimArray(t, "K"), eos_replaced=flagged, valid=channels.pop("valid"))
    if "photo_rate" in channels:
        data["photo_rate"] = SimArray(channels.pop("photo_rate"), "s^-1")
        # A zero slope has no finite linear relaxation time. Divide in Gyr
        # to retain long times even if the reciprocal in seconds overflows.
        with np.errstate(divide="ignore", over="ignore"):
            time = units.s.in_units("Gyr") / channels.pop("restoring_rate")
        data["hydrogen_relaxation_time"] = SimArray(time, "Gyr")
    densities = {"nH": nh}
    if "electron_abundance" in channels:
        xe = channels["electron_abundance"]
        densities["ne"] = nh * xe
        data["ne"] = SimArray(densities["ne"], "cm^-3")
        data["electron_abundance"] = SimArray(xe, "1")
    atomic_masses = ATOMIC_MASSES | p.atomic_masses
    basis = "volume" if p.table is None else p.table["rate_basis"]
    for name, fraction in channels.items():
        if name in ("cooling", "heating"):
            rate = _specific_rate(fraction, basis, rho, densities)
            data["radiative_" + name] = SimArray(rate, _SPECIFIC)
        elif name not in HYDROGEN and name != "electron_abundance":
            data["f" + name] = SimArray(fraction, "1")
            element = ion_stage(name)[0]
            if element in abundances:
                gas_fraction = abundances[element] * fraction
                data["X" + name] = SimArray(gas_fraction, "1")
                data["n" + name] = SimArray(rho * gas_fraction / (atomic_masses[element] * _ATOMIC_UNIT_G), "cm^-3")
                if mass is not None:
                    data["m" + name] = SimArray(mass * gas_fraction, "Msol")
    if "cooling" in channels and "heating" in channels:
        # Scaling the two terms separately can round a small net loss
        # or gain to zero even when the supplied coefficients differ.
        loss = _specific_rate(channels["cooling"] - channels["heating"], basis, rho, densities)
        data.update(_net_rates(gas, p, loss, energy))
        if "cooling_time" in data and flagged.any():
            data["cooling_time"][flagged] = np.nan
    return data
