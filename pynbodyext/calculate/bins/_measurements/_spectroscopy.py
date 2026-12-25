"""Shared gas inputs and projected spectroscopic moments."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.kernels.moments import grouped_dispersion
from pynbodyext.util._gas_inputs import _band_power
from pynbodyext.util._particle_fields import _ratio, gas_scalar, gas_volume

if TYPE_CHECKING:
    from pynbody.snapshot import SimSnap


def inputs(sim: SimSnap, params: Any) -> tuple[np.ndarray, np.ndarray]:
    low, high = params.min_temperature, params.max_temperature
    for bound in (low,) if high is None else (low, high):
        raw = np.asarray(bound)
        if raw.shape or raw.dtype.kind not in "iuf" or not np.isfinite(raw) or bound <= 0:
            raise ValueError("Temperature bounds must be positive finite scalars.")
    if high is not None and low >= high:
        raise ValueError("max_temperature must exceed min_temperature.")
    volume = gas_volume(sim)
    temperature = gas_scalar(sim, params.temperature_field, "K")

    return volume, temperature


def measure(
    sim: SimSnap,
    params: Any,
    volume: np.ndarray,
    temperature: np.ndarray,
    data: dict[str, Any],
    group: np.ndarray,
    shape: tuple[int, ...],
) -> dict[str, Any]:
    low, high = params.min_temperature, params.max_temperature
    selected = (group >= 0) & (temperature >= low)
    if high is not None:
        selected &= temperature < high
    T = temperature[selected]
    index = group[selected]
    size = int(np.prod(shape))
    data["count"] = np.bincount(index, minlength=size).reshape(shape)
    data["min_temperature"] = SimArray(low, "K")
    if high is not None:
        data["max_temperature"] = SimArray(high, "K")

    def total(values: np.ndarray) -> np.ndarray:
        summed = np.bincount(index, weights=values, minlength=size)
        if not np.isfinite(summed).all():
            raise ValueError("Weighted sums must be finite.")
        return summed.astype(float, copy=False).reshape(shape)

    def measure(key: str, unit: str, output: str, w: np.ndarray) -> np.ndarray:
        weight = total(w)
        data[key] = SimArray(weight, unit)
        data[output] = SimArray(_ratio(total(w * T), weight), "K")
        return weight

    ne = gas_scalar(sim, params.electron_field, "cm^-3")
    nh = gas_scalar(sim, params.hydrogen_field, "cm^-3")
    em = ne * volume * nh
    spec = ne[selected] ** 2 * volume[selected] * (T * units.k.in_units("keV K^-1")) ** (-0.75)
    measure("spectroscopic_weight", "cm^-3 keV^-3/4", "spectroscopic_temperature", spec)
    measure("mass", "Msol", "mass_weighted_temperature", gas_scalar(sim, "mass", "Msol")[selected])
    w = em[selected]
    weight = measure("emission_measure", "cm^-3", "emission_weighted_temperature", w)
    data["velocity_weight"] = "emission_measure"
    if params.xray_coefficient_field is not None or params.emissivity_field is not None:
        w = _band_power(
            sim,
            volume,
            em,
            xray_coefficient_field=params.xray_coefficient_field,
            emissivity_field=params.emissivity_field,
        )[selected]
        weight = measure("xray_luminosity", "erg s^-1", "xray_temperature", w)
        data["velocity_weight"] = "xray_luminosity"
    speed = gas_scalar(sim, "v" + data["los_axis"], "km s^-1", signed=True)[selected]
    mean = _ratio(total(w * speed), weight)
    # The common kinematics reducer centres on a particle before forming the
    # weighted mean. Rounding that mean to an absolute speed can broaden a cold line.
    sigma = grouped_dispersion(speed, index, w, size).reshape(shape)
    if not np.isfinite(sigma[weight > 0]).all():
        raise ValueError("Weighted sums must be finite.")
    data["velocity"] = SimArray(mean, "km s^-1")
    data["dispersion"] = SimArray(sigma, "km s^-1")
    return data
