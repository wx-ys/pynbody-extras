"""Band-integrated luminosities from optically thin plasma spectra."""

from collections.abc import Mapping
from copy import deepcopy
from typing import Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap

from pynbodyext.calculate import BinNDResult, CalculatorBase, Param, PropertyBase
from pynbodyext.calculate.bins.images import ImagePlan, ProjectionImage
from pynbodyext.calculate.params.fields import record_init_value

from ._gas import gas_scalar, gas_volume
from .observables import _grid
from .species import check_gas_input

__all__ = ["XRayBands", "xray_band_table"]

_KEV = units.Unit("keV").ratio("erg")
_SPECTRAL = "erg cm^3 s^-1 keV^-1"


def _values(field: Any, target: str, name: str) -> np.ndarray:
    array = np.asarray(field)
    if array.dtype.kind not in "iuf":
        raise ValueError(f"{name} must have real numeric entries.")
    values = array.astype(float, copy=False)
    if units.has_unit(field):
        values = values * field.units.ratio(target)
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError(f"{name} must have finite nonnegative entries.")
    return values


def _axis(field: Any, target: str, name: str) -> np.ndarray:
    grid = _values(field, target, name)
    if grid.ndim != 1 or grid.size < 2 or grid[0] <= 0 or np.any(np.diff(grid) <= 0):
        raise ValueError(f"{name} must have at least two positive increasing samples.")
    return grid


def xray_band_table(
    temperature: Any,
    energy_edges: Any,
    emissivity: Any,
    *,
    bands: Mapping[str, Any] | None = None,
    hydrogen_density: Any = None,
    metal_emissivity: Any = None,
    redshift: float = 0.0,
) -> dict[str, Any]:
    """Compress an explicit differential energy coefficient table into bands.

    Temperature (K), optional hydrogen nucleus density (cm^-3), and energy
    (keV) are increasing, positive axes. Coefficients in erg cm^3/s/keV
    multiply n_e n_H. Their shape is (nT, [nH,] nE-1), constant per channel.
    Optional additive metal coefficients are per solar metallicity.
    Observed band limits in keV are multiplied by 1+z before integration.
    Photon rates integrate the reciprocal photon energy over each overlap.
    The returned plain mapping is small enough to retain in recipe keys.
    """
    t = _axis(temperature, "K", "temperature")
    e = _axis(energy_edges, "keV", "energy_edges")
    nh = None if hydrogen_density is None else _axis(hydrogen_density, "cm^-3", "hydrogen_density")
    if (
        np.ndim(redshift) != 0
        or np.asarray(redshift).dtype.kind not in "iuf"
        or not np.isfinite(redshift)
        or redshift < 0
    ):
        raise ValueError("redshift must be finite and nonnegative.")
    if bands is None:
        bands = {"soft": (0.5, 2.0), "hard": (2.0, 8.0)}
    if not bands or not isinstance(bands, Mapping):
        raise ValueError("Supply one or more named bands.")
    spectra = [_values(emissivity, _SPECTRAL, "emissivity")]
    if metal_emissivity is not None:
        spectra.append(_values(metal_emissivity, _SPECTRAL, "metal_emissivity"))
    shape = (len(t), len(e) - 1) if nh is None else (len(t), len(nh), len(e) - 1)
    if any(a.shape != shape for a in spectra):
        raise ValueError(f"Expected spectral coefficients with shape {shape}.")
    data: dict[str, Any] = {}
    for name, limits in bands.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Each band needs a name.")
        bounds = _axis(limits, "keV", "band limits")
        if len(bounds) != 2:
            raise ValueError("Supply two limits for each band.")
        lo, hi = bounds * (1 + redshift)
        if lo < e[0] or hi > e[-1]:
            raise ValueError(f"Source-frame band {name!r} falls outside the energy table.")
        start = np.maximum(lo, e[:-1])
        width = np.maximum(0.0, np.minimum(hi, e[1:]) - start)
        weights = np.column_stack((width, np.log1p(width / start) / _KEV))
        coeff = np.concatenate([spec @ weights for spec in spectra], axis=-1)
        data[name] = {"limits_keV": tuple(map(float, bounds)), "coefficients": tuple(map(float, coeff.ravel()))}
    return {
        "temperature_K": tuple(map(float, t)),
        "hydrogen_cm3": None if nh is None else tuple(map(float, nh)),
        "redshift": float(redshift),
        "metals": metal_emissivity is not None,
        "bands": data,
    }


def _brackets(grid: np.ndarray, values: np.ndarray, name: str) -> tuple[np.ndarray, np.ndarray]:
    if np.any((values < grid[0]) | (values > grid[-1])):
        raise ValueError(f"{name} is outside the spectral table. Select gas within its physical range.")
    left = np.searchsorted(grid, values, side="right").clip(1, len(grid) - 1) - 1
    log_grid = np.log(grid)
    fraction = (np.log(values) - log_grid[left]) / (log_grid[left + 1] - log_grid[left])
    return left, fraction[:, None]


def _interpolate(
    coeff: np.ndarray, t: tuple[np.ndarray, np.ndarray], h: tuple[np.ndarray, np.ndarray] | None
) -> np.ndarray:
    i, w = t
    if h is None:
        return (1 - w) * coeff[i] + w * coeff[i + 1]
    j, f = h
    low = (1 - w) * coeff[i, j] + w * coeff[i + 1, j]
    high = (1 - w) * coeff[i, j + 1] + w * coeff[i + 1, j + 1]
    return (1 - f) * low + f * high


def _hardness(hard: Any, soft: Any) -> SimArray:
    h, s = np.asarray(hard), np.asarray(soft)
    return SimArray(np.divide(h - s, h + s, out=np.full_like(h, np.nan), where=h + s > 0), "1")


@PropertyBase.dataclass
class XRayBands(PropertyBase[dict[str, Any]]):
    """Measure energy and photon luminosities from xray_band_table.

    Coefficients are interpolated linearly in log T and optional log n_H.
    Number densities accept field names or matching GasSpecies.field inputs.
    Supply physical number densities and a metallicity in solar units for
    tables with metals. Supply a Cartesian grid for intrinsic brightness
    per steradian. No distance, attenuation, response or dimming is applied.
    Hardness is (hard-soft)/(hard+soft) for the selected pair of band names.
    """

    signature_name = "pynbodyext.properties.XRayBands"

    table: Mapping[str, Any]
    bins: Param[BinNDResult | None] = Param(default=None, kw_only=True)
    temperature_field: str = Param.static(default="temp", kw_only=True)
    electron_field: Param[str | SimArray] = Param(default="ne", kw_only=True)
    hydrogen_field: Param[str | SimArray] = Param(default="nH", kw_only=True)
    metallicity_field: str | None = Param.static(default=None, kw_only=True)
    hardness: tuple[str, str] | None = Param.static(default=("soft", "hard"), kw_only=True)

    def __post_init__(self) -> None:
        check_gas_input(self.electron_field, "ne")
        check_gas_input(self.hydrogen_field, "nH")
        if isinstance(self.bins, CalculatorBase) and self.bins.scope.transforms:
            raise ValueError("Apply transforms to XRayBands or its Pipeline instead of bins.")
        if not isinstance(self.table, Mapping) or not self.table.get("bands"):
            raise ValueError("Use xray_band_table to supply the spectral coefficients.")
        if self.table["metals"] != (self.metallicity_field is not None):
            raise ValueError("A metal table and metallicity_field must be supplied together.")
        if self.hardness is not None and (
            len(self.hardness) != 2
            or len(set(self.hardness)) != 2
            or any(name not in self.table["bands"] for name in self.hardness)
        ):
            raise ValueError("Specify hardness=(soft_name,hard_name) from the bands or None.")
        self.table = deepcopy(self.table)
        record_init_value(self, "table", self.table)

    def image(self, band: str, *, field: str = "surface_brightness") -> ImagePlan:
        """Select a source-frame map while retaining the full upstream spectral table."""
        if self.bins is None:
            raise ValueError("Supply a projected grid to measure X-ray images.")
        if band not in self.table["bands"] or field not in (
            "luminosity",
            "photon_luminosity",
            "surface_brightness",
            "photon_surface_brightness",
        ):
            raise ValueError("Select an existing energy band and a luminosity or surface brightness field.")
        return ProjectionImage(field, band)(self)

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, Any]:
        table = params.table
        bins = params.bins
        result: dict[str, Any] = {"redshift": table["redshift"], "bands": {}}
        if bins is not None:
            grid, group = _grid(sim, bins)
            result.update(grid)
            inside = group >= 0
            indices = group[inside]
            result["count"] = np.bincount(indices, minlength=bins.nbins).reshape(bins.shape_bins)
            area = np.asarray(grid["pixel_area"].in_units("cm^2"))
        else:
            result["count"] = len(sim)

        def total(values: np.ndarray, unit: str) -> SimArray:
            if bins is None:
                sums = values.sum()
            else:
                sums = np.bincount(indices, weights=values[inside], minlength=bins.nbins).reshape(bins.shape_bins)
            if not np.isfinite(sums).all():
                raise ValueError("Non-finite luminosity.")
            return SimArray(np.asarray(sums, dtype=float), unit)

        nh = gas_scalar(sim, params.hydrogen_field, "cm^-3")
        em = gas_volume(sim) * gas_scalar(sim, params.electron_field, "cm^-3") * nh
        temp = gas_scalar(sim, params.temperature_field, "K")
        tg = _axis(table["temperature_K"], "K", "temperature")
        t = _brackets(tg, temp, "temperature")
        h = None
        shape: tuple[int, ...] = (len(tg),)
        if table["hydrogen_cm3"] is not None:
            density = _axis(table["hydrogen_cm3"], "cm^-3", "hydrogen_density")
            h = _brackets(density, nh, "hydrogen density")
            shape = (len(tg), len(density))
        metals = gas_scalar(sim, params.metallicity_field, "1") if table["metals"] else None
        for name, band in table["bands"].items():
            coefficients = _values(band["coefficients"], "1", "coefficients").reshape(
                *shape, 2 if metals is None else 4
            )
            rates = _interpolate(coefficients, t, h)
            if metals is not None:
                rates = rates[:, :2] + metals[:, None] * rates[:, 2:]
            lum = total(em * rates[:, 0], "erg s^-1")
            photons = total(em * rates[:, 1], "s^-1")
            values = {"luminosity": lum, "photon_luminosity": photons, "limits_keV": band["limits_keV"]}
            if bins is not None:
                values["surface_brightness"] = SimArray(np.asarray(lum) / (4 * np.pi * area), "erg s^-1 cm^-2 sr^-1")
                values["photon_surface_brightness"] = SimArray(
                    np.asarray(photons) / (4 * np.pi * area), "s^-1 cm^-2 sr^-1"
                )
            result["bands"][name] = values
        if params.hardness is not None:
            soft, hard = (result["bands"][name] for name in params.hardness)
            for prefix in ("", "photon_"):
                key = prefix + "luminosity"
                result[prefix + "hardness_ratio"] = _hardness(hard[key], soft[key])
        return result
