"""Thermal and emission-weighted observables from hot gas."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.util._particle_fields import _ratio, gas_scalar
from pynbodyext.util.arrays import scalar_in_units as _scalar

from ._groups import register_columns, requests
from ._measurements._gas_maps import _band_power, gas_volume
from ._projection import CARTESIAN_PLANES, _grid, cartesian
from .arrays import BinsArray  # noqa: TC001 - public result annotations
from .extensions import BinQuery  # noqa: TC001 - public result annotations
from .statistics import Dispersion

if TYPE_CHECKING:
    from pynbody.snapshot import SimSnap

    from .result import BinNDResult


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
        w = _band_power(sim, params, volume, em)[selected]
        weight = measure("xray_luminosity", "erg s^-1", "xray_temperature", w)
        data["velocity_weight"] = "xray_luminosity"
    speed = gas_scalar(sim, "v" + data["los_axis"], "km s^-1", signed=True)[selected]
    mean = _ratio(total(w * speed), weight)
    # The common kinematics reducer centres on a particle before forming the
    # weighted mean. Rounding that mean to an absolute speed can broaden a cold line.
    sigma = Dispersion("disp").vectorized_call(speed, index, w, size).reshape(shape)
    if not np.isfinite(sigma[weight > 0]).all():
        raise ValueError("Weighted sums must be finite.")
    data["velocity"] = SimArray(mean, "km s^-1")
    data["dispersion"] = SimArray(sigma, "km s^-1")
    return data


@dataclass(frozen=True, kw_only=True)
class _Options:
    min_temperature: float | None = None
    max_temperature: float | None = None
    electron_field: str = "ne"
    hydrogen_field: str = "nH"
    temperature_field: str = "temp"
    xray_coefficient_field: str | None = None
    emissivity_field: str | None = None

    def __post_init__(self) -> None:
        if self.min_temperature is None:
            raise ValueError("Choose an explicit min_temperature with queries.spectroscopy().")
        if self.xray_coefficient_field is not None and self.emissivity_field is not None:
            raise ValueError("Specify only one X-ray field.")
        fields = [self.electron_field, self.hydrogen_field, self.temperature_field]
        fields.extend(v for v in (self.xray_coefficient_field, self.emissivity_field) if v is not None)
        if any(not isinstance(v, str) or not v.strip() for v in fields):
            raise ValueError("Gas field names must be nonempty strings.")


@dataclass(frozen=True)
class SpectroscopicQueries:
    """Hot gas measurements, using an explicit lower-inclusive temperature threshold."""

    count: BinQuery[BinsArray]
    mass: BinQuery[BinsArray]
    spectroscopic_weight: BinQuery[BinsArray]
    spectroscopic_temperature: BinQuery[BinsArray]
    mass_weighted_temperature: BinQuery[BinsArray]
    emission_measure: BinQuery[BinsArray]
    emission_weighted_temperature: BinQuery[BinsArray]
    velocity: BinQuery[BinsArray]
    dispersion: BinQuery[BinsArray]
    xray_luminosity: BinQuery[BinsArray]
    xray_temperature: BinQuery[BinsArray]


_NAMES = {key: "spectroscopy_" + key for key in SpectroscopicQueries.__annotations__}


def spectroscopy(
    *,
    min_temperature: float | str,
    max_temperature: float | str | None = None,
    electron_field: str = "ne",
    hydrogen_field: str = "nH",
    temperature_field: str = "temp",
    xray_coefficient_field: str | None = None,
    emissivity_field: str | None = None,
) -> SpectroscopicQueries:
    """Select gas at [min_temperature, max_temperature) in K.

    Use two Cartesian axes.
    """
    settings = _Options(
        min_temperature=_scalar(min_temperature, "K", "min_temperature"),
        max_temperature=None if max_temperature is None else _scalar(max_temperature, "K", "max_temperature"),
        electron_field=electron_field,
        hydrogen_field=hydrogen_field,
        temperature_field=temperature_field,
        xray_coefficient_field=xray_coefficient_field,
        emissivity_field=emissivity_field,
    )
    return requests(SpectroscopicQueries, _NAMES, settings)


def _maps(grid: BinNDResult, params: _Options) -> dict[str, Any]:
    volume, temp = inputs(grid.sim, params)
    data, group = _grid(grid.sim, grid)
    return measure(grid.sim, params, volume, temp, data, group, grid.shape_bins)


def register() -> None:
    register_columns(
        _NAMES,
        _Options,
        _maps,
        version=1,
        condition=cartesian,
        coordinates=CARTESIAN_PLANES,
        ndim=2,
        particles=("mass", "rho", "vel"),
        hidden=tuple(_NAMES),
    )
