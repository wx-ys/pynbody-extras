"""Gas halo and equilibrium calculations shared by all measurement adapters."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING, Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.calculate.bins.axes import BinAxis
from pynbodyext.kernels.radial import _enclosed
from pynbodyext.util._particle_fields import (
    _ratio,
    check_field_names as _check_names,
    gas_scalar,
    gas_volume,
    shell_radii,
)
from pynbodyext.util.arrays import increasing_edges as _boundaries

from ._freefall import _G, _cooling, _radii_and_mass, shell_geometry

if TYPE_CHECKING:
    from pynbody.snapshot import SimSnap

    from pynbodyext.calculate.bins._particle_inputs import ParticleInputs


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
    _check_names(params.thermal_field)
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


@dataclass(frozen=True, slots=True)
class _Cells:
    """Flat temperature phase within each shell. Reserve label zero for excluded particles."""

    labels: np.ndarray
    shape: tuple[int, int]

    def total(self, values: np.ndarray | None = None) -> np.ndarray:
        size = self.shape[0] * self.shape[1]
        summed = np.bincount(self.labels, weights=values, minlength=size + 1)[1:]
        # np.bincount returns integer zeros on empty input even with weights.
        return (summed if values is None else summed.astype(float, copy=False)).reshape(self.shape)


class CGM:
    """Load only inputs used by a group, sharing labels across groups on one live grid.

    The full Property uses a single instance. Queries retain labels and reduced
    arrays only. Per-particle physical quantities expire with this short-lived
    instance, including any dynamic arrays supplied to the Property.
    """

    def __init__(self, sim: SimSnap, params: Any, axis: BinAxis, cuts: np.ndarray, grid: ParticleInputs | None = None):
        self.sim = sim
        self.params = params
        self.axis = axis
        self.cuts = cuts
        self.grid = grid

    def _partition(self) -> _Cells:
        if len(self.sim.gas) != len(self.sim):
            raise ValueError("Select gas particles before measuring gas shells.")
        # The full property promises temperatures even without phase cuts.
        # Validate that supplied field before deriving any radial coordinate.
        temperature = self.temperature if self.grid is None or self.cuts.size else None
        radius = shell_radii(self.sim)
        if self.grid is None:
            shells, _ = self.axis.assign(radius)
        else:
            _, shells = shell_geometry(self.grid)
        phases = self.cuts.size + 1
        labels = shells * phases + 1
        if self.cuts.size and temperature is not None:
            labels += np.searchsorted(self.cuts, temperature, side="right")
            labels[shells < 0] = 0
        labels.flags.writeable = False
        return _Cells(labels, (self.axis.nbins, phases))

    @cached_property
    def cells(self) -> _Cells:
        if self.grid is None:
            return self._partition()
        key = (CGM._partition, self.params.temperature_cuts, self.params.temperature_field if self.cuts.size else None)
        return self.grid.queries.group(key, self._partition)

    @cached_property
    def mass(self) -> np.ndarray:
        return gas_scalar(self.sim, "mass", "Msol", readonly=True)

    @cached_property
    def masses(self) -> np.ndarray:
        if self.grid is None:
            return self.cells.total(self.mass)
        return self.grid.queries.group(
            (CGM, "mass", self.params.temperature_cuts, self.params.temperature_field),
            lambda: self.cells.total(self.mass),
        )

    @cached_property
    def temperature(self) -> np.ndarray:
        return gas_scalar(self.sim, self.params.temperature_field, "K", readonly=True)

    @cached_property
    def volume(self) -> np.ndarray:
        return gas_volume(self.sim)

    @cached_property
    def electrons(self) -> np.ndarray:
        return gas_scalar(self.sim, self.params.electron_field, "cm^-3", readonly=True)

    def counts(self) -> dict[str, np.ndarray]:
        return {"count": self.cells.total()}

    def mass_budget(self) -> dict[str, np.ndarray]:
        masses = self.masses
        return {"mass": SimArray(masses, "Msol"), "mass_fraction": _ratio(masses, masses.sum(axis=1, keepdims=True))}

    def volume_budget(self) -> dict[str, np.ndarray]:
        volumes = self.cells.total(self.volume)
        return {
            "volume": SimArray(volumes, "cm^3").in_units("kpc^3"),
            "volume_fraction": _ratio(volumes, volumes.sum(axis=1, keepdims=True)),
        }

    def emission(self) -> dict[str, np.ndarray]:
        nh = gas_scalar(self.sim, self.params.hydrogen_field, "cm^-3", readonly=True)
        return {"emission_measure": SimArray(self.cells.total(self.electrons * nh * self.volume), "cm^-3")}

    def mean_temperature(self) -> dict[str, np.ndarray]:
        return {"temperature": SimArray(_ratio(self.cells.total(self.temperature * self.mass), self.masses), "K")}

    def entropy(self) -> dict[str, np.ndarray]:
        kt = self.temperature * units.k.in_units("keV K^-1")
        entropy = _ratio(kt, np.cbrt(self.electrons) ** 2)
        entropy[self.mass == 0] = 0.0
        return {"entropy": SimArray(_ratio(self.cells.total(entropy * self.mass), self.masses), "keV cm^2")}

    def cooling(self) -> dict[str, np.ndarray]:
        if self.params.cooling_time_field is None and self.params.cooling_rate_field is None:
            return {}
        time, cooling = _cooling(self.sim, self.params)
        cooling_mass = self.cells.total(self.mass * cooling)
        return {
            "cooling_time": SimArray(_ratio(self.cells.total(time * self.mass), cooling_mass), "Gyr"),
            "cooling_mass_fraction": _ratio(cooling_mass, self.masses),
        }


def measure_cgm(sim: SimSnap, params: Any, axis: BinAxis, edges: np.ndarray, cuts: np.ndarray) -> dict[str, np.ndarray]:
    """Evaluate the complete product with one partition and one set of physical inputs."""
    gas = CGM(sim, params, axis, cuts)
    return {
        "radial_edges": SimArray(edges, sim["pos"].units, sim=sim.ancestor).in_units("kpc"),
        "temperature_cuts": SimArray(cuts.copy(), "K"),
        **gas.counts(),
        **gas.mass_budget(),
        **gas.volume_budget(),
        **gas.mean_temperature(),
        **gas.entropy(),
        **gas.emission(),
        **gas.cooling(),
    }
