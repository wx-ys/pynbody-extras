"""Particle Jeans scales and mass-weighted profiles shared by calculator adapters."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from pynbody.array import SimArray

from pynbodyext.kernels.dynamics import _total
from pynbodyext.kernels.jeans import _DENSITY, _SPEED, jeans_scales
from pynbodyext.util._particle_fields import _ratio, _real_scalar, gas_scalar

from ._radial import _geometry

if TYPE_CHECKING:
    from pynbody.snapshot import SimSnap

    from pynbodyext.calculate.bins._particle_inputs import ParticleInputs


def _resolution(sim: SimSnap, fixed: Any, field: str | None, unit: str, default: np.ndarray) -> np.ndarray:
    if fixed is not None:
        if not _real_scalar(fixed) or not 0 < fixed < np.inf:
            raise ValueError(f"Resolution must be a positive finite scalar in {unit}.")
        return np.full(len(sim), fixed, dtype=float)
    return gas_scalar(sim, field, unit, positive=True) if field else default


def _profile(sim: SimSnap, bins: ParticleInputs, mass: np.ndarray, data: dict[str, Any]) -> dict[str, Any]:
    profile = _geometry(sim, bins)
    assigned = bins.model.particle_bin
    if assigned is None:
        raise ValueError("A particle Jeans profile requires bin membership.")
    valid = assigned >= 0
    group, weight = assigned[valid], mass[valid]
    n = bins.nbins
    total = _total(group, weight, n)
    profile["count"] = np.bincount(group, minlength=n)
    profile["mass"] = SimArray(total, "Msol")
    for key in ("jeans_mass", "jeans_length", "mass_ratio", "length_ratio"):
        value = data[key]
        summed = _total(group, weight * np.asarray(value)[valid], n)
        profile[key] = SimArray(_ratio(summed, total), value.units)
    unresolved = _total(group, weight * ~data["resolved"][valid], n)
    profile["unresolved_mass_fraction"] = SimArray(_ratio(unresolved, total), "1")
    return profile


def validate(params: Any) -> None:
    if not isinstance(params.sound_speed_model, str) or not params.sound_speed_model.strip():
        raise ValueError("Supply a nonempty sound_speed_model.")
    fields = (params.sound_speed_field, params.dispersion_field, params.length_field, params.mass_field)
    if params.sound_speed_field is None or any(
        x is not None and (not isinstance(x, str) or not x.strip()) for x in fields
    ):
        raise ValueError("Supply nonempty field names.")
    if params.length_field is not None and params.resolution_length is not None:
        raise ValueError("Specify length_field or resolution_length.")
    if params.mass_field is not None and params.resolution_mass is not None:
        raise ValueError("Specify mass_field or resolution_mass.")
    if not _real_scalar(params.length_factor) or not 0 < params.length_factor < np.inf:
        raise ValueError("length_factor must be finite and positive.")
    if params.length_field is None and params.length_factor != 1:
        raise ValueError("length_factor applies only to length_field.")
    for cut in (params.min_length_ratio, params.min_mass_ratio):
        if not _real_scalar(cut) or not 0 <= cut < np.inf:
            raise ValueError("Resolution thresholds must be finite and nonnegative.")


def evaluate(sim: SimSnap, bins: ParticleInputs | None, params: Any) -> dict[str, Any]:
    if len(sim.gas) != len(sim):
        raise ValueError("Select gas before measuring Jeans scales.")
    rho = gas_scalar(sim, "rho", _DENSITY, positive=True)
    mass = gas_scalar(sim, "mass", "Msol", positive=True)
    sound = gas_scalar(sim, params.sound_speed_field, _SPEED)
    sigma = gas_scalar(sim, params.dispersion_field, _SPEED) if params.dispersion_field else None
    result: dict[str, Any] = jeans_scales(rho, sound, dispersion=sigma)
    dx = _resolution(sim, params.resolution_length, params.length_field, "kpc", np.cbrt(mass / rho))
    dx *= params.length_factor
    dm = _resolution(sim, params.resolution_mass, params.mass_field, "Msol", mass)
    length_ratio = np.asarray(result["jeans_length"]) / dx
    mass_ratio = np.asarray(result["jeans_mass"]) / dm
    resolved = (length_ratio >= params.min_length_ratio) & (mass_ratio >= params.min_mass_ratio)
    total = mass.sum()
    result.update(
        assumptions={
            "sound_speed_model": params.sound_speed_model,
            "sound_speed_field": params.sound_speed_field,
            "dispersion_field": params.dispersion_field,
            "length_source": params.length_field
            or ("fixed" if params.resolution_length is not None else "equal_volume"),
            "length_factor": params.length_factor,
            "mass_source": params.mass_field or ("fixed" if params.resolution_mass is not None else "mass"),
            "min_length_ratio": params.min_length_ratio,
            "min_mass_ratio": params.min_mass_ratio,
        },
        resolution_length=SimArray(dx, "kpc"),
        resolution_mass=SimArray(dm, "Msol"),
        length_ratio=SimArray(length_ratio, "1"),
        mass_ratio=SimArray(mass_ratio, "1"),
        resolved=resolved,
        unresolved_mass_fraction=SimArray(mass[~resolved].sum() / total if total else np.nan, "1"),
    )
    if bins is not None:
        result["profile"] = _profile(sim, bins, mass, result)
    return result
