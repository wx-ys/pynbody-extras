"""Spherical halo mass profiles, gas pressure support and cooling."""

from typing import Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap

from pynbodyext.calculate import BinAxis, CalcRuntime, Param, PropertyBase

from ._gas import _boundaries, freeze_axis, gas_scalar, resolve_shell_params
from .cgm import _cooling, _ratio
from .star_formation import _check_names

__all__ = ["HaloEquilibrium"]

_G = units.G.in_units("kpc^3 Msol^-1 Gyr^-2")
_PRESSURE = "Msol kpc^-1 Gyr^-2"


def _radii_and_mass(sim: SimSnap) -> tuple[np.ndarray, np.ndarray]:
    if not len(sim):
        return np.empty(0), np.empty(0)
    xyz = np.asarray(sim["pos"], dtype=float)
    if not np.isfinite(xyz).all():
        raise ValueError("Particle positions must be finite.")
    return np.linalg.norm(xyz, axis=1), gas_scalar(sim, "mass", "Msol")


def _enclosed(radius: np.ndarray, mass: np.ndarray, limits: np.ndarray) -> np.ndarray:
    """Mass strictly inside each radius, including matter below the first shell."""
    # Sort the small set of apertures instead of the particle catalogue.
    unique, index = np.unique(limits.ravel(), return_inverse=True)
    groups = np.searchsorted(unique, radius, side="right")
    cumulative = np.bincount(groups, weights=mass, minlength=unique.size).astype(float, copy=False).cumsum()
    return cumulative[index].reshape(limits.shape)


def _derivative(radius: np.ndarray, pressure: np.ndarray) -> np.ndarray:
    """Differentiate only contiguous runs of populated shells."""
    result = np.full_like(radius, np.nan)
    edges = np.flatnonzero(np.diff(np.isfinite(pressure), prepend=False, append=False))
    for start, stop in edges.reshape(-1, 2):
        if stop - start >= 2:
            result[start:stop] = np.gradient(pressure[start:stop], radius[start:stop])
    return result


def _gas_profile(gas: SimSnap, axis: BinAxis, params: Any) -> dict[str, np.ndarray]:
    radii, mass = _radii_and_mass(gas)
    group, inside = axis.assign(radii)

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


@PropertyBase.dataclass
class HaloEquilibrium(PropertyBase[dict[str, np.ndarray]]):
    """Compare pressure support with the gravity of all selected particles.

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
    Results use physical kpc, Msol and Gyr. Empty bins have zero gas mass.
    Missing gradients, zero-weight means and zero denominators yield NaN.
    """

    signature_name = "pynbodyext.properties.HaloEquilibrium"

    radial_edges: Param[Any] = Param(field_name="pos")
    cosmic_baryon_fraction: float = Param.static(kw_only=True)
    pressure_field: str | None = Param.static(default=None, kw_only=True)
    mean_molecular_weight: float | None = Param.static(default=None, kw_only=True)
    temperature_field: str = Param.static(default="temp", kw_only=True)
    gamma: float = Param.static(default=5.0 / 3.0, kw_only=True)
    thermal_field: str = Param.static(default="u", kw_only=True)
    cooling_time_field: str | None = Param.static(default=None, kw_only=True)
    cooling_rate_field: str | None = Param.static(default=None, kw_only=True)

    def __post_init__(self) -> None:
        freeze_axis(self, "radial_edges")
        if self.cooling_time_field is not None and self.cooling_rate_field is not None:
            raise ValueError("Supply a cooling time or a cooling rate, not both.")
        if self.pressure_field is not None and self.mean_molecular_weight is not None:
            raise ValueError("Use only one of pressure_field and mean_molecular_weight.")
        _check_names(self.temperature_field, self.thermal_field)
        for field in (self.cooling_time_field, self.cooling_rate_field, self.pressure_field):
            if field is not None:
                _check_names(field)
        for name in ("cosmic_baryon_fraction", "mean_molecular_weight", "gamma"):
            value = getattr(self, name)
            if name == "mean_molecular_weight" and value is None:
                continue
            if np.ndim(value) or np.asarray(value).dtype.kind not in "iuf" or not 0 < value < np.inf:
                raise ValueError(f"{name} must be finite and positive.")
        if self.cosmic_baryon_fraction > 1 or self.gamma <= 1:
            raise ValueError("Require cosmic_baryon_fraction <= 1 and gamma > 1.")

    def resolve_params(self, runtime: CalcRuntime) -> dict[str, Any]:
        return resolve_shell_params(runtime, super().resolve_params(runtime))

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, np.ndarray]:
        edges = _boundaries(params.radial_edges, "radial_edges")
        if edges.size < 2 or edges[0] < 0:
            raise ValueError("radial_edges must contain at least two nonnegative radii.")
        axis = BinAxis("r", "r", edges[:-1], edges[1:], include_rightmost=False)
        physical = SimArray(edges, sim["pos"].units, sim=sim.ancestor).in_units("kpc")
        radius = (np.asarray(physical[:-1]) + np.asarray(physical[1:])) / 2
        result = _gas_profile(sim.gas, axis, params)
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
