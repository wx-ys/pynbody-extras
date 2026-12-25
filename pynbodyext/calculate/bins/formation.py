"""Star formation law on physical annuli or Cartesian pixels."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.util._particle_fields import _ratio, gas_scalar
from pynbodyext.util.arrays import scalar_in_units as _scalar

from ._groups import register_columns, requests
from ._projection import CARTESIAN_PLANES, _edges_kpc, _grid, cartesian
from .arrays import BinsArray  # noqa: TC001 - public result annotations
from .extensions import BinQuery  # noqa: TC001 - public result annotations

if TYPE_CHECKING:
    from pynbody.snapshot import SimSnap

    from .result import BinNDResult


def _check_names(*names: str) -> None:
    if any(not isinstance(name, str) or not name.strip() for name in names):
        raise ValueError("Stellar and gas field names must be nonempty strings.")


def _time(value: Any, label: str) -> float:
    raw = np.asarray(value)
    if raw.shape or raw.dtype.kind not in "iuf" or not np.isfinite(raw) or value <= 0:
        raise ValueError(f"{label} must be a positive finite time.")
    return float(value)


def _birth_times(stars: SimSnap, field: str) -> np.ndarray:
    try:
        return gas_scalar(stars, field, "Gyr", signed=True)
    except KeyError:
        if field != "tform":
            raise
    # Match the Pynbody tform conversion, excluding nonpositive scale
    # factors before the cosmology calculation (e.g. wind particles).
    scale = gas_scalar(stars, "aform", "1", signed=True)
    valid = scale > 0
    time = np.full(len(stars), -1.0)
    if valid.any():
        from pynbody.analysis import cosmology

        time[valid] = cosmology.age(stars, 1.0 / scale[valid] - 1.0, unit="Gyr")
    if not np.isfinite(time).all():
        raise ValueError("Nonfinite tform derived from aform.")
    return time


def _population(stars: SimSnap, params: Any) -> tuple[float, np.ndarray, np.ndarray]:
    now = params.now
    if now is None:
        stamp = stars.properties.get("time")
        if not (units.has_units(stamp) or units.is_unit(stamp)):
            raise ValueError("Supply now or a snapshot time with units.")
        now = stamp.in_units("Gyr", **stars.conversion_context())
    now = _time(now, "Observation time")
    if not len(stars):
        return now, np.empty(0), np.empty(0)
    birth = _birth_times(stars, params.time_field)
    if np.any(birth > np.nextafter(now, np.inf)):
        raise ValueError(f"{params.time_field} exceeds the observation time.")
    formed = gas_scalar(stars, params.mass_field, "Msol")
    return now, np.minimum(birth, now), formed


def _recent(now: float, birth: np.ndarray, formed: np.ndarray, window: float) -> np.ndarray:
    """Particle rates averaged over the last window in Gyr, including both endpoints."""
    width = _time(window, "window")
    # The uncertainty in now - width is set by the larger input, not by
    # the possibly tiny difference (e.g. 1 Gyr - 0.95 Gyr = 50 Myr).
    lower = max(0.0, (now - width) - np.spacing(now))
    return np.where(birth >= lower, formed / (width * 1e9), 0.0)


def _geometry(sim: SimSnap, bins: BinNDResult) -> dict[str, Any]:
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
    bins: BinNDResult, params: Any, *, sim: SimSnap | None = None, stellar: bool = True, instantaneous: bool = True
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
        now, birth, formed = _population(bins.star.sim, params)
        recent = _recent(now, birth, formed, params.window)
        result["window"] = SimArray(params.window, "Gyr")
        result["now"] = SimArray(now, "Gyr")
        add_rates("", total(bins.star.model.particle_bin, recent))
    if instantaneous and params.gas_sfr_field is not None:
        instant = gas_scalar(gas, params.gas_sfr_field, "Msol yr^-1") if len(gas) else np.empty(0)
        add_rates("gas_", total(gas_group, instant))
    return result


@dataclass(frozen=True, kw_only=True)
class _Options:
    window: float = 0.1
    gas_sfr_field: str | None = None
    mass_field: str = "massform"
    time_field: str = "tform"
    now: float | None = None

    def __post_init__(self) -> None:
        _time(self.window, "window")
        _check_names(self.mass_field, self.time_field)
        if self.gas_sfr_field is not None:
            _check_names(self.gas_sfr_field)
        if self.now is not None:
            _time(self.now, "now")


@dataclass(frozen=True)
class StarFormationQueries:
    """Stars born within the specified window and optional instantaneous gas rates."""

    gas_mass: BinQuery[BinsArray]
    gas_surface_density: BinQuery[BinsArray]
    sfr: BinQuery[BinsArray]
    sfr_surface_density: BinQuery[BinsArray]
    depletion_time: BinQuery[BinsArray]
    gas_sfr: BinQuery[BinsArray]
    gas_sfr_surface_density: BinQuery[BinsArray]
    gas_depletion_time: BinQuery[BinsArray]


_NAMES = {key: key for key in StarFormationQueries.__annotations__}


def star_formation(
    *,
    window: float | str = "100 Myr",
    gas_sfr_field: str | None = None,
    mass_field: str = "massform",
    time_field: str = "tform",
    now: float | str | None = None,
) -> StarFormationQueries:
    """Request projected star formation.

    Bare times use Gyr, gas SFR needs gas_sfr_field.
    """
    settings = _Options(
        window=_scalar(window, "Gyr", "window"),
        gas_sfr_field=gas_sfr_field,
        mass_field=mass_field,
        time_field=time_field,
        now=None if now is None else _scalar(now, "Gyr", "now"),
    )
    return requests(StarFormationQueries, _NAMES, settings)


def _gas_only(bins: BinNDResult, params: _Options) -> dict[str, Any]:
    return measure(bins, params, stellar=False)


def _recent_stars(bins: BinNDResult, params: _Options) -> dict[str, Any]:
    return measure(bins, params, instantaneous=False)


def register() -> None:
    # Instantaneous gas diagnostics need neither formation fields nor a snapshot clock.
    for gas, kernel in ((False, _recent_stars), (True, _gas_only)):
        names = {k: v for k, v in _NAMES.items() if k.startswith("gas_") == gas}
        register_columns(
            names,
            _Options,
            kernel,
            version=1,
            condition=_projected,
            coordinates=(("rxy",), *CARTESIAN_PLANES),
            particles=("mass",),
            hidden=("gas_sfr", "gas_sfr_surface_density", "gas_depletion_time"),
        )
