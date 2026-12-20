"""Spherical dynamical times and gas cooling on particles or shells."""

from typing import Any, Literal

import numpy as np
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap

from pynbodyext.calculate import BinAxis, CalcRuntime, Param, PropertyBase

from ._gas import _boundaries, freeze_axis, resolve_shell_params
from .cgm import _check_cooling_inputs, _cooling, _ratio
from .equilibrium import _G, _enclosed, _radii_and_mass
from .species import GasSpeciesField
from .star_formation import _check_names

__all__ = ["FreeFallProfile"]


def _times(radius: np.ndarray, mass: np.ndarray, local: bool) -> np.ndarray:
    coefficient = 2.0 if local else np.pi**2 / 8.0
    result = np.sqrt(_ratio(coefficient * radius**3, _G * mass))
    result[radius == 0] = np.nan
    return result


def _shell_cooling(
    axis: BinAxis, radii: np.ndarray, mass: np.ndarray, time: np.ndarray, fall: np.ndarray, midpoint: np.ndarray
) -> dict[str, np.ndarray]:
    group, inside = axis.assign(radii)

    def total(value: np.ndarray) -> np.ndarray:
        return np.bincount(group[inside], weights=value[inside], minlength=axis.nbins).astype(float, copy=False)

    cooling = np.isfinite(time)
    paired = cooling & np.isfinite(fall)
    cooling_mass = total(mass * cooling)
    paired_mass = total(mass * paired)
    mean_time = _ratio(total(mass * np.where(cooling, time, 0)), cooling_mass)
    ratios = _ratio(time, fall)
    return {
        "cooling_mass_fraction": _ratio(cooling_mass, total(mass)),
        "cooling_time": SimArray(mean_time, "Gyr"),
        "cooling_to_free_fall": _ratio(mean_time, midpoint),
        "paired_mass": SimArray(paired_mass, "Msol"),
        "mean_cooling_to_free_fall": _ratio(total(mass * np.where(paired, ratios, 0)), paired_mass),
        "ratio_of_means": _ratio(total(mass * np.where(paired, time, 0)), total(mass * np.where(paired, fall, 0))),
    }


@PropertyBase.dataclass
class FreeFallProfile(PropertyBase[dict[str, Any]]):
    """Measure free-fall times using all selected gravitating families.

    Center and unwrap the halo first. The default mean_density convention
    uses sqrt(3 pi / (32 G rho_bar)) for the mean enclosed density. local
    uses sqrt(2 r³ / (G M)) as in HaloEquilibrium. strict counts M(<r),
    inclusive counts M(<=r), treating every particle at the same radius
    alike. Zero radius or zero enclosed mass gives NaN.

    Without radial_edges, radius, enclosed_mass and free_fall_time follow
    the input order. Optional cooling_time and cooling_to_free_fall are
    NaN outside gas and for nonpositive losses. Supply a cooling time or
    a specific loss rate and stored specific internal energy. Both
    cooling inputs accept a field name or a matching GasSpecies.field.

    With radial_edges, evaluate gravity at arithmetic shell midpoints.
    Shells are half open and bare edges use position units. cooling_time
    averages cooling gas by mass and cooling_to_free_fall divides it by
    the midpoint free-fall time. On particles with both times defined,
    mean_cooling_to_free_fall averages individual ratios by mass, whereas
    ratio_of_means divides the mass-weighted means. paired_mass records
    that common sample. Undefined averages are NaN. Outputs use physical
    kpc, Msol and Gyr.
    """

    signature_name = "pynbodyext.properties.FreeFallProfile"

    radial_edges: Param[Any] = Param(default=None, field_name="pos")
    boundary: Literal["strict", "inclusive"] = Param.static(default="strict", kw_only=True)
    definition: Literal["mean_density", "local"] = Param.static(default="mean_density", kw_only=True)
    cooling_time_field: Param[str | SimArray] | None = Param(default=None, kw_only=True)
    cooling_rate_field: Param[str | SimArray] | None = Param(default=None, kw_only=True)
    thermal_field: str = Param.static(default="u", kw_only=True)

    def __post_init__(self) -> None:
        _check_cooling_inputs(self.cooling_time_field, self.cooling_rate_field)
        freeze_axis(self, "radial_edges")
        if self.boundary not in ("strict", "inclusive") or self.definition not in ("mean_density", "local"):
            raise ValueError("Invalid free-fall definition or enclosed mass boundary.")
        _check_names(self.thermal_field)

    def resolve_params(self, runtime: CalcRuntime) -> dict[str, Any]:
        return resolve_shell_params(runtime, super().resolve_params(runtime))

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, Any]:
        radii, mass = _radii_and_mass(sim)
        scale = sim["pos"].units.ratio("kpc", **sim.conversion_context())
        local = params.definition == "local"
        axis = None
        limits = radii
        result: dict[str, Any] = {}
        if params.radial_edges is not None:
            edges = _boundaries(params.radial_edges, "radial_edges")
            if edges.size < 2 or edges[0] < 0:
                raise ValueError("radial_edges must contain at least two nonnegative radii.")
            axis = BinAxis("r", "r", edges[:-1], edges[1:], include_rightmost=False)
            limits = (edges[:-1] + edges[1:]) / 2
            result["radial_edges"] = SimArray(edges * scale, "kpc")
            result["profile_definition"] = {
                "free_fall": params.definition,
                "boundary": params.boundary,
                "cooling_time": self.cooling_time_field.signature_key
                if isinstance(self.cooling_time_field, GasSpeciesField)
                else self.cooling_time_field,
                "cooling_rate": self.cooling_rate_field.signature_key
                if isinstance(self.cooling_rate_field, GasSpeciesField)
                else self.cooling_rate_field,
                "thermal_field": params.thermal_field,
            }

        def enclosed(r: np.ndarray) -> np.ndarray:
            # Advancing the upper bound by exactly one representable step
            # admits ties without swallowing a distinct neighbouring radius.
            upper = np.nextafter(r, np.inf) if params.boundary == "inclusive" else r
            return _enclosed(radii, mass, upper)

        masses = enclosed(limits)
        fall = _times(limits * scale, masses, local)
        result.update(
            radius=SimArray(limits * scale, "kpc"),
            enclosed_mass=SimArray(masses, "Msol"),
            free_fall_time=SimArray(fall, "Gyr"),
        )
        if params.cooling_time_field is not None or params.cooling_rate_field is not None:
            gas = sim.gas
            rows = gas.get_index_list(sim)
            time = np.full(len(sim), np.nan)
            if len(gas):
                cooling, keep = _cooling(gas, params)
                time[rows[keep]] = cooling[keep]
            if axis is None:
                result["cooling_time"] = SimArray(time, "Gyr")
                result["cooling_to_free_fall"] = _ratio(time, fall)
            else:
                gas_r = radii[rows]
                particle_fall = _times(gas_r * scale, enclosed(gas_r), local)
                result.update(_shell_cooling(axis, gas_r, mass[rows], time[rows], particle_fall, fall))
        return result
