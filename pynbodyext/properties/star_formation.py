"""Star formation inferred from stellar populations in a common particle selection."""

from typing import Any

import numpy as np
from pynbody import units
from pynbody.analysis import cosmology
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap

from pynbodyext.calculate import BinAxis, BinNDResult, CalcRuntime, CalculatorBase, Param, PropertyBase
from pynbodyext.calculate.params import RuntimeValueResolver, resolve_value_for

from ._gas import _boundaries, gas_scalar
from .cgm import _ratio
from .observables import _edges_kpc, _grid

__all__ = ["StarFormationHistory", "StarFormationLaw", "StarFormationRate"]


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
    # Permit one ULP of roundoff from converting equivalent times to Gyr.
    lower = np.nextafter(now - width, -np.inf) if width < now else 0.0
    return np.where(birth >= lower, formed / (width * 1e9), 0.0)


@PropertyBase.dataclass
class StarFormationRate(PropertyBase[SimArray]):
    """Recent mean formation rate of the current stellar members in Msol/yr.

    Bare window and now values are in Gyr. The default now is the snapshot
    time. The interval includes both endpoints and uses the requested width.
    Supply the initial mass field explicitly when named differently. Using
    mass_field="mass" intentionally weights by surviving mass. Negative
    formation times are excluded. Set specific=True to divide by the current
    stellar mass and return a rate in inverse years, NaN at zero mass.

    Examples
    --------
    >>> recent = StarFormationRate("50 Myr", mass_field="InitialMass")
    >>> recent(sim)  # doctest: +SKIP
    """

    signature_name = "pynbodyext.properties.StarFormationRate"

    window: Param[Any] = Param(default="100 Myr", target_units="Gyr")
    mass_field: str = Param.static(default="massform", kw_only=True)
    time_field: str = Param.static(default="tform", kw_only=True)
    now: Param[Any] = Param(default=None, target_units="Gyr", kw_only=True)
    specific: bool = Param.static(default=False, kw_only=True)

    def __post_init__(self) -> None:
        _check_names(self.mass_field, self.time_field)
        if not isinstance(self.specific, bool):
            raise ValueError("specific must be a boolean.")

    def calculate(self, sim: SimSnap, params: Any = None) -> SimArray:
        stars = sim.star
        now, birth, formed = _population(stars, params)
        rate = _recent(now, birth, formed, params.window).sum()
        if params.specific:
            mass = gas_scalar(stars, "mass", "Msol")[birth >= 0].sum() if len(stars) else 0
            return SimArray(rate / mass if mass > 0 else np.nan, "yr^-1")
        return SimArray(rate, "Msol yr^-1")


def _axis(name: str, values: Any) -> BinAxis:
    edges = _boundaries(values, name)
    if len(edges) < 2 or edges[0] < 0:
        raise ValueError(f"{name} requires at least two nonnegative edges.")
    return BinAxis(name, name, edges[:-1], edges[1:], include_rightmost=True)


def _time_bins(axis: BinAxis, birth: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Keep the inclusive edge convention through one ULP of unit roundoff."""
    # Correct the comparison only, preserving the original widths and times.
    compare = np.nextafter(birth, axis.maxs[-1], out=birth.copy(), where=birth > 0)
    return axis.assign(compare)


def _milestones(birth: np.ndarray, formed: np.ndarray, group: np.ndarray, size: int) -> np.ndarray:
    """First stellar birth times reaching 10, 50 and 90 per cent of formed mass."""
    result = np.full((3, size), np.nan)
    order = np.lexsort((birth, group))
    starts = np.searchsorted(group[order], np.arange(size + 1))
    for ring, (start, end) in enumerate(zip(starts[:-1], starts[1:], strict=True)):
        indices = order[start:end]
        cumulative = formed[indices].cumsum()
        if len(cumulative) and cumulative[-1] > 0:
            selected = np.searchsorted(cumulative, cumulative[-1] * np.array([0.1, 0.5, 0.9]))
            result[:, ring] = birth[indices[selected]]
    return result


@PropertyBase.dataclass
class StarFormationHistory(PropertyBase[dict[str, Any]]):
    """Formation history of the selected stars, optionally in current cylindrical annuli.

    Parameters
    ----------
    time_edges : sequence
        Nonnegative increasing formation times. Numbers are in Gyr.
    windows : sequence, optional
        Positive durations in Gyr or with units for the recent SFR and sSFR.
    radial_edges : sequence, optional
        Current cylindrical radius boundaries in kpc or with units. Apply
        centering, disk alignment and any vertical cut before measurement.
    mass_field, time_field : str
        Initial stellar mass and formation time fields. The defaults are
        massform and tform. Supply mass_field="mass" to count surviving mass.
    now : time, optional
        End of the recent windows, defaulting to the snapshot time.

    Returns
    -------
    dict
        Time bins contain count, formed_mass, sfr, cumulative_mass and
        cumulative_fraction. Both axes include the final right edge.
        t10, t50 and t90 give the earliest formation times (Gyr) reaching
        those fractions of the mass within the histogram. Burstiness is
        the duration-weighted standard deviation of binned SFR divided by
        its mean. The recent_sfr and recent_ssfr arrays and current
        stellar_mass use all nonnegative birth times independently of
        the histogram limits. Rates use Msol/yr or 1/yr, masses use Msol.
        A supplied radial axis precedes the time or window axis.
        Empty bins have zero totals. Undefined ratios and times are NaN.

    Notes
    -----
    Stars are assigned by present membership and position. Accreted
    populations contribute, and formation radii cannot be inferred.
    """

    signature_name = "pynbodyext.properties.StarFormationHistory"

    time_edges: Param[Any] = Param(target_units="Gyr")
    windows: Param[Any] = Param(default=("10 Myr", "50 Myr", "100 Myr", "500 Myr"), target_units="Gyr", kw_only=True)
    radial_edges: Param[Any] = Param(default=None, target_units="kpc", kw_only=True)
    mass_field: str = Param.static(default="massform", kw_only=True)
    time_field: str = Param.static(default="tform", kw_only=True)
    now: Param[Any] = Param(default=None, target_units="Gyr", kw_only=True)

    def __post_init__(self) -> None:
        _check_names(self.mass_field, self.time_field)

    def resolve_params(self, runtime: CalcRuntime) -> dict[str, Any]:
        values = super().resolve_params(runtime)
        for name, target in (("time_edges", "Gyr"), ("windows", "Gyr"), ("radial_edges", "kpc")):
            if isinstance(values[name], (list, tuple)):
                resolver = RuntimeValueResolver(runtime.ctx, runtime.input, ("init", name))
                values[name] = [resolve_value_for(resolver, edge, target_units=target) for edge in values[name]]
        return values

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, Any]:
        stars = sim.star
        now, birth, formed = _population(stars, params)
        axis = _axis("time_edges", params.time_edges)
        time_bin, inside = _time_bins(axis, birth)
        windows = np.atleast_1d(np.asarray(params.windows))
        if windows.ndim != 1 or not len(windows):
            raise ValueError("windows must contain one or more durations.")
        result: dict[str, Any] = {"time_edges": SimArray(axis.edges, "Gyr"), "now": SimArray(now, "Gyr")}

        row: int | slice
        if params.radial_edges is None:
            ring = np.zeros(len(stars), dtype=int)
            size, row = 1, 0
        else:
            radial = _axis("radial_edges", params.radial_edges)
            radius = np.asarray(stars["rxy"].in_units("kpc"), dtype=float) if len(stars) else np.empty(0)
            if not np.isfinite(radius).all():
                raise ValueError("Projected stellar radii must be finite.")
            ring, selected = radial.assign(radius)
            inside &= selected
            size, row = radial.nbins, slice(None)
            result["radial_edges"] = SimArray(radial.edges, "kpc")

        group = ring[inside] * axis.nbins + time_bin[inside]
        shape = (size, axis.nbins)
        count = np.bincount(group, minlength=size * axis.nbins).reshape(shape)
        mass = np.bincount(group, weights=formed[inside], minlength=size * axis.nbins).astype(float).reshape(shape)
        cumulative = mass.cumsum(axis=1)
        sfr = mass / (axis.widths * 1e9)
        mean = np.average(sfr, weights=axis.widths, axis=1)
        std = np.sqrt(np.average((sfr - mean[:, None]) ** 2, weights=axis.widths, axis=1))
        times = _milestones(birth[inside], formed[inside], ring[inside], size)

        valid = (birth >= 0) & (ring >= 0)

        def total(values: np.ndarray) -> np.ndarray:
            return np.bincount(ring[valid], weights=values[valid], minlength=size).astype(float, copy=False)

        current = total(gas_scalar(stars, "mass", "Msol")) if len(stars) else np.zeros(size)
        rates = np.column_stack([total(_recent(now, birth, formed, window)) for window in windows])
        result.update(
            count=count[row],
            formed_mass=SimArray(mass[row], "Msol"),
            sfr=SimArray(sfr[row], "Msol yr^-1"),
            cumulative_mass=SimArray(cumulative[row], "Msol"),
            cumulative_fraction=_ratio(cumulative, cumulative[:, -1:])[row],
            t10=SimArray(times[0, row], "Gyr"),
            t50=SimArray(times[1, row], "Gyr"),
            t90=SimArray(times[2, row], "Gyr"),
            burstiness=_ratio(std, mean)[row],
            windows=SimArray(windows.astype(float), "Gyr"),
            stellar_mass=SimArray(current[row], "Msol"),
            recent_sfr=SimArray(rates[row], "Msol yr^-1"),
            recent_ssfr=SimArray(_ratio(rates, current[:, None])[row], "yr^-1"),
        )
        return result


def _geometry(sim: SimSnap, bins: BinNDResult) -> dict[str, Any]:
    if not isinstance(bins, BinNDResult) or bins.sim is not sim:
        raise ValueError("Use the same bins and particle selection for both gas and stars.")
    if bins.ndim == 2:
        result, _ = _grid(sim, bins)
        result["area"] = result.pop("pixel_area")
        return result
    if bins.ndim != 1 or bins.axes[0].prop != "rxy":
        raise ValueError("Use projected rxy annuli or two Cartesian axes.")
    edges = _edges_kpc(sim, bins, 0)
    area = np.pi * np.diff(edges**2)
    if edges[0] < 0 or np.any(area <= 0) or not np.isfinite(area).all():
        raise ValueError("Annuli require finite, nonnegative radii and positive areas.")
    return {"radial_edges": SimArray(edges, "kpc"), "area": SimArray(area, "kpc^2")}


@PropertyBase.dataclass
class StarFormationLaw(PropertyBase[dict[str, Any]]):
    """Gas and SFR surface densities and depletion times in a shared grid.

    Supply bins on the full selection using one rxy axis or two distinct
    Cartesian axes. Choose the frame and depth before the measurement.
    The recent rate uses the same arguments as StarFormationRate. Set
    gas_sfr_field to include a separate instantaneous gas estimate.

    Outputs include gas_mass in Msol, area in kpc², gas_surface_density
    in Msol/pc², sfr in Msol/yr, sfr_surface_density in Msol/yr/kpc² and
    depletion_time in Gyr. The optional gas_sfr, gas_sfr_surface_density
    and gas_depletion_time use the same units. Empty totals are zero.
    Depletion times are NaN where the corresponding SFR is zero.
    """

    signature_name = "pynbodyext.properties.StarFormationLaw"

    bins: Param[BinNDResult]
    window: Param[Any] = Param(default="100 Myr", target_units="Gyr", kw_only=True)
    gas_sfr_field: str | None = Param.static(default=None, kw_only=True)
    mass_field: str = Param.static(default="massform", kw_only=True)
    time_field: str = Param.static(default="tform", kw_only=True)
    now: Param[Any] = Param(default=None, target_units="Gyr", kw_only=True)

    def __post_init__(self) -> None:
        _check_names(self.mass_field, self.time_field)
        if self.gas_sfr_field is not None:
            _check_names(self.gas_sfr_field)
        if isinstance(self.bins, CalculatorBase) and self.bins.scope.transforms:
            raise ValueError("Apply transforms to StarFormationLaw or its Pipeline instead of bins.")

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, Any]:
        bins = params.bins
        result = _geometry(sim, bins)
        area = np.asarray(result["area"])
        stars, gas = bins.star.sim, bins.gas.sim
        now, birth, formed = _population(stars, params)
        recent = _recent(now, birth, formed, params.window)

        def total(group: np.ndarray, values: np.ndarray) -> np.ndarray:
            keep = group >= 0
            summed = np.bincount(group[keep], weights=values[keep], minlength=bins.nbins)
            return summed.astype(float, copy=False).reshape(bins.shape_bins)

        gas_group = bins.gas.model.particle_bin
        mass = total(gas_group, gas_scalar(gas, "mass", "Msol") if len(gas) else np.empty(0))
        result["gas_mass"] = SimArray(mass, "Msol")
        result["gas_surface_density"] = SimArray(mass / area, "Msol kpc^-2").in_units("Msol pc^-2")
        result["window"] = SimArray(params.window, "Gyr")
        result["now"] = SimArray(now, "Gyr")

        def add_rates(prefix: str, rate: np.ndarray) -> None:
            result[prefix + "sfr"] = SimArray(rate, "Msol yr^-1")
            result[prefix + "sfr_surface_density"] = SimArray(rate / area, "Msol yr^-1 kpc^-2")
            result[prefix + "depletion_time"] = SimArray(_ratio(mass, rate) * 1e-9, "Gyr")

        add_rates("", total(bins.star.model.particle_bin, recent))
        if params.gas_sfr_field is not None:
            instant = gas_scalar(gas, params.gas_sfr_field, "Msol yr^-1") if len(gas) else np.empty(0)
            add_rates("gas_", total(gas_group, instant))
        return result
