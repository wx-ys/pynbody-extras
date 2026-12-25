"""Projected gas measurements on live particle membership."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from pynbody.array import SimArray

from pynbodyext.calculate.bins._projection import _grid
from pynbodyext.kernels.gas import _C_CGS, _THOMSON_CM2, _Y_PER_K, temperature_cuts
from pynbodyext.util._gas_inputs import _band_power, _nuclei
from pynbodyext.util._particle_fields import gas_scalar, gas_volume

if TYPE_CHECKING:
    from pynbody.snapshot import SimSnap

    from pynbodyext.calculate.bins._particle_inputs import ParticleInputs


def validate_columns(params: Any) -> None:
    if params.number_field is None:
        if params.element_field is None or params.atomic_mass is None:
            raise ValueError("Supply number_field or both element_field and atomic_mass.")
    elif any(field is not None for field in (params.element_field, params.atomic_mass, params.ion_fraction_field)):
        raise ValueError("number_field cannot be combined with element or ion inputs.")
    for field in (params.element_field, params.ion_fraction_field, params.temperature_field):
        if field is not None and (not isinstance(field, str) or not field.strip()):
            raise ValueError("Column field names must be nonempty strings.")


def validate_projection(params: Any) -> None:
    if not isinstance(params.sz, bool):
        raise ValueError("sz must be a boolean.")
    if params.xray_coefficient_field is not None and params.emissivity_field is not None:
        raise ValueError("Specify only one of xray_coefficient_field and emissivity_field.")
    if not params.sz and params.xray_coefficient_field is None and params.emissivity_field is None:
        raise ValueError("Enable SZ or supply an X-ray field.")
    fields = [params.temperature_field]
    fields.extend(f for f in (params.xray_coefficient_field, params.emissivity_field) if f is not None)
    if any(not isinstance(f, str) or not f.strip() for f in fields):
        raise ValueError("Gas field names must be nonempty strings.")


def project_columns(sim: SimSnap, params: Any, bins: ParticleInputs) -> dict[str, Any]:
    if len(sim.gas) != len(sim):
        raise ValueError("Select gas before measuring columns.")
    data, pixels = _grid(sim, bins)
    inside = pixels >= 0
    particles = _nuclei(
        sim,
        number_field=params.number_field,
        element_field=params.element_field,
        atomic_mass=params.atomic_mass,
        ion_fraction_field=params.ion_fraction_field,
    )
    cuts = temperature_cuts(params.temperature_cuts)
    phases = cuts.size + 1
    group = pixels[inside] * phases
    if cuts.size:
        temp = gas_scalar(sim, params.temperature_field, "K")
        group += np.searchsorted(cuts, temp[inside], side="right")
    totals = np.bincount(group, weights=particles[inside], minlength=bins.nbins * phases)
    area = np.asarray(data["pixel_area"].in_units("cm^2"))
    columns = totals.reshape(*area.shape, phases) / area[..., None]
    if not np.isfinite(columns).all():
        raise ValueError("Column densities must be finite.")
    data["temperature_cuts"] = SimArray(cuts, "K")
    data["count"] = np.bincount(pixels[inside], minlength=bins.nbins).reshape(area.shape)
    data["column_density"] = SimArray(columns.sum(axis=-1), "cm^-2")
    data["phase_columns"] = SimArray(columns, "cm^-2")
    return data


def project_gas(sim: SimSnap, params: Any, bins: ParticleInputs) -> dict[str, Any]:
    result, group = _grid(sim, bins)
    inside = group >= 0
    pixels = group[inside]
    result["count"] = np.bincount(pixels, minlength=bins.nbins).reshape(bins.shape_bins)
    area = np.asarray(result["pixel_area"].in_units("cm^2"))
    volume = gas_volume(sim)

    def total(values: np.ndarray) -> np.ndarray:
        summed = np.bincount(pixels, weights=values[inside], minlength=bins.nbins)
        if not np.isfinite(summed).all():
            raise ValueError("Projected totals must be finite.")
        return summed.reshape(bins.shape_bins).astype(float, copy=False)

    if params.sz or params.xray_coefficient_field is not None:
        electrons = gas_scalar(sim, params.electron_field, "cm^-3") * volume
    if params.sz:
        temperature = gas_scalar(sim, params.temperature_field, "K")
        velocity = gas_scalar(sim, "v" + result["los_axis"], "cm s^-1", signed=True)
        cross_section = _THOMSON_CM2 * electrons
        result["optical_depth"] = SimArray(total(cross_section) / area, "1")
        result["compton_y"] = SimArray(total(cross_section * temperature) * _Y_PER_K / area, "1")
        result["ksz_delta_t_over_t"] = SimArray(-total(cross_section * velocity) / _C_CGS / area, "1")
    if params.xray_coefficient_field is None and params.emissivity_field is None:
        return result
    em = None
    if params.xray_coefficient_field is not None:
        em = electrons * gas_scalar(sim, params.hydrogen_field, "cm^-3")
    luminosity = total(
        _band_power(
            sim,
            volume,
            em,
            xray_coefficient_field=params.xray_coefficient_field,
            emissivity_field=params.emissivity_field,
        )
    )
    result["xray_luminosity"] = SimArray(luminosity, "erg s^-1")
    result["xray_surface_brightness"] = SimArray(luminosity / (4 * np.pi * area), "erg s^-1 cm^-2 sr^-1")
    return result
