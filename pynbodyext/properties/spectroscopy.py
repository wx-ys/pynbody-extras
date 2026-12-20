"""Spectroscopic-like and radiation-weighted measurements of hot gas."""

from typing import Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap

from pynbodyext.calculate import BinNDResult, CalcRuntime, CalculatorBase, Param, PropertyBase

from ._gas import gas_scalar, gas_volume, resolve_shell_params, shell_axis
from .cgm import _ratio
from .observables import _band_power, _grid
from .species import check_gas_input

__all__ = ["SpectroscopicTemperature"]


def _selection(sim: SimSnap, params: Any, temp: np.ndarray) -> tuple[dict[str, Any], np.ndarray, tuple[int, ...]]:
    if params.bins is not None:
        data, group = _grid(sim, params.bins)
        if params.los_axis is not None and params.los_axis != data["los_axis"]:
            raise ValueError("los_axis must be perpendicular to the projection.")
        if np.size(params.temperature_cuts):
            raise ValueError("temperature_cuts require radial_edges. Select a temperature range for maps.")
        return data, group, params.bins.shape_bins

    axis, edges, cuts = shell_axis(params)
    pos = sim["pos"]
    xyz = np.asarray(pos, dtype=float)
    if not np.isfinite(xyz).all():
        raise ValueError("Positions must be finite.")
    shell, inside = axis.assign(np.sqrt(np.einsum("ij,ij->i", xyz, xyz)))
    phases = cuts.size + 1
    group = np.where(inside, shell * phases + np.searchsorted(cuts, temp, side="right"), -1)
    data = {
        "radial_edges": SimArray(edges, pos.units, sim=sim.ancestor).in_units("kpc"),
        "temperature_cuts": SimArray(cuts, "K"),
        "los_axis": params.los_axis or "z",
    }
    return data, group, (axis.nbins, phases)


@PropertyBase.dataclass
class SpectroscopicTemperature(PropertyBase[dict[str, Any]]):
    """Compare temperature estimators on an explicit hot-gas selection.

    Supply a two-axis Cartesian grid or radial_edges for spherical shells.
    Both share the conventions of GasProjection and CGMProfile respectively.
    Shells allow optional temperature_cuts and a velocity axis (default z).
    A map uses the remaining axis. The selected temperature interval includes
    min_temperature and excludes max_temperature. Bare limits are in K.

    Supply electron and hydrogen nucleus number densities and a temperature.
    Both number densities accept field names or matching GasSpecies.field inputs.
    The spectroscopic-like weight is ne² V (kT in keV)^(-3/4) with V=m/rho.
    Choose a hot range appropriate to the approximation. The result is a
    temperature proxy in K, without any detector response or spectral fit.
    Mass and emission measure weighted temperatures are also returned.
    An optional band coefficient or volume emissivity adds the band
    luminosity and luminosity-weighted temperature.

    Velocity and population dispersion (km/s) use luminosity if requested,
    otherwise emission measure. Empty groups have zero weight, and all
    means with zero total weight are NaN.
    """

    signature_name = "pynbodyext.properties.SpectroscopicTemperature"

    bins: Param[BinNDResult | None] = Param(default=None)
    min_temperature: Param[Any] = Param(target_units="K", kw_only=True)
    max_temperature: Param[Any] = Param(default=None, target_units="K", kw_only=True)
    radial_edges: Param[Any] = Param(default=None, field_name="pos", kw_only=True)
    temperature_cuts: Param[Any] = Param(default=(), target_units="K", kw_only=True)
    los_axis: str | None = Param.static(default=None, kw_only=True)
    electron_field: Param[str | SimArray] = Param(default="ne", kw_only=True)
    hydrogen_field: Param[str | SimArray] = Param(default="nH", kw_only=True)
    temperature_field: str = Param.static(default="temp", kw_only=True)
    xray_coefficient_field: str | None = Param.static(default=None, kw_only=True)
    emissivity_field: str | None = Param.static(default=None, kw_only=True)

    def __post_init__(self) -> None:
        check_gas_input(self.electron_field, "ne")
        check_gas_input(self.hydrogen_field, "nH")
        if (self.bins is None) == (self.radial_edges is None):
            raise ValueError("Specify exactly one of bins or radial_edges.")
        if isinstance(self.bins, CalculatorBase) and self.bins.scope.transforms:
            raise ValueError("Apply transforms to the measurement or its Pipeline instead of bins.")
        if self.los_axis not in (None, "x", "y", "z"):
            raise ValueError("los_axis must be x, y or z.")
        if self.xray_coefficient_field is not None and self.emissivity_field is not None:
            raise ValueError("Specify only one X-ray field.")
        fields = [self.temperature_field]
        fields.extend(v for v in (self.xray_coefficient_field, self.emissivity_field) if v is not None)
        if any(not isinstance(f, str) or not f.strip() for f in fields):
            raise ValueError("Gas field names must be nonempty strings.")

    def resolve_params(self, runtime: CalcRuntime) -> dict[str, Any]:
        return resolve_shell_params(runtime, super().resolve_params(runtime))

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, Any]:
        low, high = params.min_temperature, params.max_temperature
        for bound in (low,) if high is None else (low, high):
            raw = np.asarray(bound)
            if raw.shape or raw.dtype.kind not in "iuf" or not np.isfinite(raw) or bound <= 0:
                raise ValueError("Temperature bounds must be positive finite scalars.")
        if high is not None and low >= high:
            raise ValueError("max_temperature must exceed min_temperature.")
        volume = gas_volume(sim)
        temperature = gas_scalar(sim, params.temperature_field, "K")
        data, group, shape = _selection(sim, params, temperature)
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
        # Centre first so that a large velocity zero point does not erase the variance.
        residual = speed - mean.ravel()[index]
        variance = _ratio(total(np.where(w > 0, w * residual**2, 0.0)), weight)
        data["velocity"] = SimArray(mean, "km s^-1")
        data["dispersion"] = SimArray(np.sqrt(variance), "km s^-1")
        return data
