"""Stellar formation rates and gas masses on annuli or projected pixels."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from pynbody.array import SimArray

from pynbodyext.calculate.bins._projection import _edges_kpc, _grid, cartesian
from pynbodyext.kernels.formation import _recent
from pynbodyext.util._particle_fields import _ratio, gas_scalar
from pynbodyext.util._stellar_inputs import _population

if TYPE_CHECKING:
    from pynbody.snapshot import SimSnap

    from pynbodyext.calculate.bins._particle_inputs import ParticleInputs


def _geometry(sim: SimSnap, bins: ParticleInputs) -> dict[str, Any]:
    if getattr(bins, "sim", None) is not sim:
        raise ValueError("Use the same bins and particle selection for both gas and stars.")
    if bins.ndim == 2:
        result, _ = _grid(sim, bins)
        result["area"] = result.pop("pixel_area")
        return result
    if bins.ndim != 1 or bins.axes[0].prop != "rxy":
        raise ValueError("Use projected rxy annuli or two Cartesian axes.")
    edges = _edges_kpc(sim, bins, 0)
    area = np.pi * np.diff(edges) * (edges[:-1] + edges[1:])
    if edges[0] < 0 or np.any(area <= 0) or not np.isfinite(area).all():
        raise ValueError("Annuli require finite, nonnegative radii and positive areas.")
    return {"radial_edges": SimArray(edges, "kpc"), "area": SimArray(area, "kpc^2")}


def _projected(bins: Any) -> bool:
    return (bins.ndim == 1 and bins.axes[0].prop == "rxy" and bins.axes[0].is_continuous) or cartesian(bins)


def measure(
    bins: ParticleInputs, params: Any, *, sim: SimSnap | None = None, stellar: bool = True, instantaneous: bool = True
) -> dict[str, Any]:
    if sim is None:
        sim = bins.sim
    result = _geometry(sim, bins)
    area = np.asarray(result["area"])
    gas = bins.gas.sim

    def total(group: np.ndarray | None, values: np.ndarray) -> np.ndarray:
        if group is None:
            raise ValueError("A star formation law requires particle membership.")
        keep = group >= 0
        summed = np.bincount(group[keep], weights=values[keep], minlength=bins.nbins)
        return summed.astype(float, copy=False).reshape(bins.shape_bins)

    gas_group = bins.gas.model.particle_bin
    mass = total(gas_group, gas_scalar(gas, "mass", "Msol") if len(gas) else np.empty(0))
    result["gas_mass"] = SimArray(mass, "Msol")
    result["gas_surface_density"] = SimArray(mass / area, "Msol kpc^-2").in_units("Msol pc^-2")

    def add_rates(prefix: str, rate: np.ndarray) -> None:
        result[prefix + "sfr"] = SimArray(rate, "Msol yr^-1")
        result[prefix + "sfr_surface_density"] = SimArray(rate / area, "Msol yr^-1 kpc^-2")
        result[prefix + "depletion_time"] = SimArray(_ratio(mass, rate) * 1e-9, "Gyr")

    if stellar:
        now, birth, formed = _population(bins.star.sim, params.now, params.time_field, params.mass_field).in_msol()
        recent = _recent(now, birth, formed, params.window)
        result["window"] = SimArray(params.window, "Gyr")
        result["now"] = SimArray(now, "Gyr")
        add_rates("", total(bins.star.model.particle_bin, recent))
    if instantaneous and params.gas_sfr_field is not None:
        instant = gas_scalar(gas, params.gas_sfr_field, "Msol yr^-1") if len(gas) else np.empty(0)
        add_rates("gas_", total(gas_group, instant))
    return result
