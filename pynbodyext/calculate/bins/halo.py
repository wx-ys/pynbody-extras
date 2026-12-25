"""Spherical pressure support and circumgalactic gas budgets on half-open shells."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.util._particle_fields import _ratio, gas_scalar
from pynbodyext.util.arrays import increasing_edges as _boundaries, scalar_in_units as _scalar

from ._groups import register_columns, requests
from ._measurements._gas_maps import gas_volume, temperature_cuts as _cuts
from ._measurements._radial import _enclosed, shell_radii
from .arrays import BinsArray  # noqa: TC001 - public result annotations
from .axes import BinAxis
from .extensions import BinQuery  # noqa: TC001 - public result annotations
from .formation import _check_names
from .freefall import _G, _cooling, _radii_and_mass, _shells, shell_geometry

if TYPE_CHECKING:
    from pynbody.snapshot import SimSnap

    from .result import BinNDResult


_PRESSURE = "Msol kpc^-1 Gyr^-2"


def _derivative(radius: np.ndarray, pressure: np.ndarray) -> np.ndarray:
    """Differentiate only contiguous runs of populated shells."""
    result = np.full_like(radius, np.nan)
    edges = np.flatnonzero(np.diff(np.isfinite(pressure), prepend=False, append=False))
    for start, stop in edges.reshape(-1, 2):
        if stop - start >= 2:
            result[start:stop] = np.gradient(pressure[start:stop], radius[start:stop])
    return result


def _gas_profile(gas: SimSnap, axis: BinAxis, params: Any, membership: np.ndarray | None) -> dict[str, np.ndarray]:
    radii, mass = _radii_and_mass(gas)
    group, inside = axis.assign(radii) if membership is None else (membership, membership >= 0)

    def total(value: np.ndarray) -> np.ndarray:
        sums = np.bincount(group[inside], weights=value[inside], minlength=axis.nbins)
        return sums.astype(float, copy=False)

    volume = pressure = np.empty(0)
    if len(gas):
        density = gas_scalar(gas, "rho", "Msol kpc^-3", positive=True)
        volume = mass / density
        if params.pressure_field is not None:
            pressure = gas_scalar(gas, params.pressure_field, _PRESSURE)
        elif params.mean_molecular_weight is not None:
            thermal_speed2 = units.k.in_units("Msol kpc^2 Gyr^-2 K^-1") / units.m_p.in_units("Msol")
            temp = gas_scalar(gas, params.temperature_field, "K")
            pressure = density * thermal_speed2 * temp / params.mean_molecular_weight
        else:
            specific_energy = gas_scalar(gas, params.thermal_field, "kpc^2 Gyr^-2")
            pressure = (params.gamma - 1) * density * specific_energy

    volumes, masses = total(volume), total(mass)
    result = {
        "enclosed_gas_mass": SimArray(_enclosed(radii, mass, axis.maxs), "Msol"),
        "gas_mass": SimArray(masses, "Msol"),
        "density": SimArray(_ratio(masses, volumes), "Msol kpc^-3"),
        "pressure": SimArray(_ratio(total(volume * pressure), volumes), _PRESSURE),
    }
    if params.cooling_time_field is not None or params.cooling_rate_field is not None:
        time, cooling = _cooling(gas, params) if len(gas) else (np.empty(0), np.empty(0, dtype=bool))
        cooling_mass = total(mass * cooling)
        result["cooling_time"] = SimArray(_ratio(total(mass * time), cooling_mass), "Gyr")
        result["cooling_mass_fraction"] = _ratio(cooling_mass, masses)
    return result


def validate_equilibrium(params: Any) -> None:
    if params.pressure_field is not None and params.mean_molecular_weight is not None:
        raise ValueError("Use only one of pressure_field and mean_molecular_weight.")
    _check_names(params.temperature_field, params.thermal_field)
    if params.pressure_field is not None:
        _check_names(params.pressure_field)
    for name in ("cosmic_baryon_fraction", "mean_molecular_weight", "gamma"):
        value = getattr(params, name)
        if name == "mean_molecular_weight" and value is None:
            continue
        if np.ndim(value) or np.asarray(value).dtype.kind not in "iuf" or not 0 < value < np.inf:
            raise ValueError(f"{name} must be finite and positive.")
    if params.cosmic_baryon_fraction > 1 or params.gamma <= 1:
        raise ValueError("Require cosmic_baryon_fraction <= 1 and gamma > 1.")


def measure_equilibrium(
    sim: SimSnap, params: Any, radial_edges: Any, *, gas_membership: np.ndarray | None = None
) -> dict[str, np.ndarray]:
    edges = _boundaries(radial_edges, "radial_edges")
    if edges.size < 2 or edges[0] < 0:
        raise ValueError("radial_edges must contain at least two nonnegative radii.")
    axis = BinAxis("r", "r", edges[:-1], edges[1:], include_rightmost=False)
    physical = SimArray(edges, sim["pos"].units, sim=sim.ancestor).in_units("kpc")
    radius = (np.asarray(physical[:-1]) + np.asarray(physical[1:])) / 2
    result = _gas_profile(sim.gas, axis, params, gas_membership)
    stellar_mass = _enclosed(*_radii_and_mass(sim.star), axis.maxs)
    limits = np.stack((axis.maxs, (axis.mins + axis.maxs) / 2))
    enclosed, midpoint_mass = _enclosed(*_radii_and_mass(sim), limits)
    baryons = stellar_mass + np.asarray(result["enclosed_gas_mass"])
    fraction = _ratio(baryons, enclosed)
    free_fall = np.sqrt(_ratio(2 * radius**3, _G * midpoint_mass))
    gradient = _derivative(radius, np.asarray(result["pressure"]))
    hse = _ratio(-(radius**2) * gradient, _G * np.asarray(result["density"]))
    result.update(
        radial_edges=physical,
        radius=SimArray(radius, "kpc"),
        enclosed_mass=SimArray(enclosed, "Msol"),
        enclosed_stellar_mass=SimArray(stellar_mass, "Msol"),
        baryon_fraction=fraction,
        baryon_retention=fraction / params.cosmic_baryon_fraction,
        midpoint_mass=SimArray(midpoint_mass, "Msol"),
        pressure_gradient=SimArray(gradient, "Msol kpc^-2 Gyr^-2"),
        hydrostatic_mass=SimArray(hse, "Msol"),
        pressure_support=_ratio(hse, midpoint_mass),
        free_fall_time=SimArray(free_fall, "Gyr"),
    )
    if "cooling_time" in result:
        result["cooling_to_free_fall"] = _ratio(np.asarray(result["cooling_time"]), free_fall)
    return result


def measure_cgm(
    sim: SimSnap,
    params: Any,
    axis: BinAxis,
    edges: np.ndarray,
    cuts: np.ndarray,
    *,
    membership: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    volume = gas_volume(sim)
    mass = gas_scalar(sim, "mass", "Msol")
    temperature = gas_scalar(sim, params.temperature_field, "K")
    ne = gas_scalar(sim, params.electron_field, "cm^-3")
    nh = gas_scalar(sim, params.hydrogen_field, "cm^-3")
    pos = sim["pos"]
    radius = shell_radii(sim)
    if membership is None:
        shells, inside = axis.assign(radius)
    else:
        shells, inside = membership, membership >= 0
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


@dataclass(frozen=True)
class EquilibriumQueries:
    """Enclosed mass, pressure support and optional gas cooling diagnostics."""

    radius: BinQuery[BinsArray]
    enclosed_mass: BinQuery[BinsArray]
    enclosed_gas_mass: BinQuery[BinsArray]
    enclosed_stellar_mass: BinQuery[BinsArray]
    gas_mass: BinQuery[BinsArray]
    density: BinQuery[BinsArray]
    pressure: BinQuery[BinsArray]
    baryon_fraction: BinQuery[BinsArray]
    baryon_retention: BinQuery[BinsArray]
    midpoint_mass: BinQuery[BinsArray]
    pressure_gradient: BinQuery[BinsArray]
    hydrostatic_mass: BinQuery[BinsArray]
    pressure_support: BinQuery[BinsArray]
    free_fall_time: BinQuery[BinsArray]
    cooling_time: BinQuery[BinsArray]
    cooling_mass_fraction: BinQuery[BinsArray]
    cooling_to_free_fall: BinQuery[BinsArray]


@dataclass(frozen=True)
class CGMPhaseQueries:
    """Budget and thermodynamic fields for one temperature interval."""

    count: BinQuery[BinsArray]
    mass: BinQuery[BinsArray]
    volume: BinQuery[BinsArray]
    mass_fraction: BinQuery[BinsArray]
    volume_fraction: BinQuery[BinsArray]
    emission_measure: BinQuery[BinsArray]
    temperature: BinQuery[BinsArray]
    entropy: BinQuery[BinsArray]
    cooling_time: BinQuery[BinsArray]
    cooling_mass_fraction: BinQuery[BinsArray]


@dataclass(frozen=True)
class CGMQueries:
    """One group of columns per phase, in increasing order of temperature."""

    phases: tuple[CGMPhaseQueries, ...]


def _check_cooling(time: str | None, rate: str | None) -> None:
    if time is not None and rate is not None:
        raise ValueError("Specify only one of cooling_time_field and cooling_rate_field.")
    for field in (time, rate):
        if field is not None:
            _check_names(field)


@dataclass(frozen=True, kw_only=True)
class _Equilibrium:
    cosmic_baryon_fraction: float | None = None
    pressure_field: str | None = None
    mean_molecular_weight: float | None = None
    temperature_field: str = "temp"
    gamma: float = 5.0 / 3.0
    thermal_field: str = "u"
    cooling_time_field: str | None = None
    cooling_rate_field: str | None = None

    def __post_init__(self) -> None:
        _check_cooling(self.cooling_time_field, self.cooling_rate_field)
        validate_equilibrium(self)


@dataclass(frozen=True, kw_only=True)
class _CGM:
    temperature_cuts: tuple[float, ...] = ()
    temperature_field: str = "temp"
    electron_field: str = "ne"
    hydrogen_field: str = "nH"
    cooling_time_field: str | None = None
    cooling_rate_field: str | None = None
    thermal_field: str = "u"
    phase: int = 0

    def __post_init__(self) -> None:
        _check_cooling(self.cooling_time_field, self.cooling_rate_field)
        _check_names(self.temperature_field, self.electron_field, self.hydrogen_field, self.thermal_field)
        _cuts(self.temperature_cuts)
        if type(self.phase) is not int or not 0 <= self.phase <= len(self.temperature_cuts):
            raise ValueError("Choose one temperature phase.")


_EQ = {key: "equilibrium_" + key for key in EquilibriumQueries.__annotations__}
_PHASE = {key: "cgm_" + key for key in CGMPhaseQueries.__annotations__}


def equilibrium(
    *,
    cosmic_baryon_fraction: float,
    pressure_field: str | None = None,
    mean_molecular_weight: float | None = None,
    temperature_field: str = "temp",
    gamma: float = 5.0 / 3.0,
    thermal_field: str = "u",
    cooling_time_field: str | None = None,
    cooling_rate_field: str | None = None,
) -> EquilibriumQueries:
    """Request pressure support and baryon retention on continuous half-open r shells.

    The total mass strictly inside each upper edge includes all selected families.
    The pressure gradient and local free-fall time use physical shell midpoints.
    Set include_rightmost=False on the radial axis.
    """
    options = _Equilibrium(
        cosmic_baryon_fraction=cosmic_baryon_fraction,
        pressure_field=pressure_field,
        mean_molecular_weight=mean_molecular_weight,
        temperature_field=temperature_field,
        gamma=gamma,
        thermal_field=thermal_field,
        cooling_time_field=cooling_time_field,
        cooling_rate_field=cooling_rate_field,
    )
    return requests(EquilibriumQueries, _EQ, options)


def cgm(
    *,
    temperature_cuts: Any = (),
    temperature_field: str = "temp",
    electron_field: str = "ne",
    hydrogen_field: str = "nH",
    cooling_time_field: str | None = None,
    cooling_rate_field: str | None = None,
    thermal_field: str = "u",
) -> CGMQueries:
    """Select gas phase columns on continuous r shells with include_rightmost=False.

    Use a gas-only view. Bare cuts are in K, with ties assigned to the hotter
    phase. Mass and volume fractions use all gas in each shell as denominator.
    """
    if units.has_units(temperature_cuts):
        temperature_cuts = temperature_cuts.in_units("K")
    if np.ndim(temperature_cuts) != 1:
        raise ValueError("temperature_cuts must be a one-dimensional sequence.")
    cuts = tuple(_scalar(v, "K", "temperature_cuts") for v in temperature_cuts)
    options = _CGM(
        temperature_cuts=cuts,
        temperature_field=temperature_field,
        electron_field=electron_field,
        hydrogen_field=hydrogen_field,
        cooling_time_field=cooling_time_field,
        cooling_rate_field=cooling_rate_field,
        thermal_field=thermal_field,
    )
    return CGMQueries(tuple(requests(CGMPhaseQueries, _PHASE, replace(options, phase=i)) for i in range(len(cuts) + 1)))


def _equilibrium(grid: BinNDResult, params: _Equilibrium) -> dict[str, Any]:
    edges, membership = shell_geometry(grid)
    gas = grid.sim.gas
    return measure_equilibrium(grid.sim, params, edges, gas_membership=membership[gas.get_index_list(grid.sim)])


def _all_phases(grid: BinNDResult, params: _CGM) -> dict[str, Any]:
    edges, membership = shell_geometry(grid)
    return measure_cgm(grid.sim, params, grid.axes[0], edges, _cuts(params.temperature_cuts), membership=membership)


def _phase(grid: BinNDResult, params: _CGM) -> dict[str, Any]:
    # Partition once per gas selection and set of cuts, independently of the
    # phase and of the number of scalar columns the user actually selects.
    base = replace(params, phase=0)
    maps = grid.queries.group((_all_phases, base), lambda: _all_phases(grid, base))
    return {key: maps[key][:, params.phase] for key in _PHASE if key in maps}


def register() -> None:
    register_columns(
        _EQ,
        _Equilibrium,
        _equilibrium,
        version=1,
        ndim=1,
        axis=("r",),
        condition=_shells,
        particles=("pos", "mass"),
        hidden=tuple(_EQ),
    )
    register_columns(
        _PHASE,
        _CGM,
        _phase,
        version=1,
        ndim=1,
        axis=("r",),
        condition=_shells,
        particles=("pos", "mass", "rho"),
        hidden=("cooling_time", "cooling_mass_fraction"),
    )
