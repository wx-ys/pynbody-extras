"""Star formation inferred from stellar populations in a common particle selection."""

from typing import Any

import numpy as np
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap

from pynbodyext.calculate.bins._measurements._formation import measure
from pynbodyext.calculate.bins._particle_inputs import particle_inputs
from pynbodyext.calculate.bins.axes import BinAxis
from pynbodyext.calculate.bins.result import BinNDResult
from pynbodyext.calculate.nodes._sequences import _resolve_sequence, freeze_axis
from pynbodyext.calculate.nodes.base import CalculatorBase
from pynbodyext.calculate.nodes.properties import PropertyBase
from pynbodyext.calculate.params.fields import Param
from pynbodyext.calculate.runtime.runtime import CalcRuntime
from pynbodyext.extensions.properties._axes import stellar_axis
from pynbodyext.kernels.formation import _recent
from pynbodyext.util._particle_fields import _ratio, check_field_names as _check_names, gas_scalar
from pynbodyext.util._stellar_inputs import _population

__all__ = ["StarFormationHistory", "StarFormationLaw", "StarFormationRate"]


@PropertyBase.dataclass
class StarFormationRate(PropertyBase[SimArray]):
    """Recent mean formation rate of the current stellar members in Msol/yr.

    Parameters
    ----------
    window : time or calculator, default 100 Myr
        Positive averaging duration. Bare numbers use Gyr.
    mass_field : str, keyword-only, default massform
        Initial stellar mass field used to sum newly formed mass.
    time_field : str, keyword-only, default tform
        Stellar formation time field.
    now : time, keyword-only, optional
        Reference time in Gyr, snapshot time if omitted.
    specific : bool, keyword-only, default False
        Divide by current stellar mass.

    Returns
    -------
    SimArray
        ``.run(sim).value`` returns a scalar rate in Msol/yr or a specific rate in
        inverse years.

    See Also
    --------
    StarFormationHistory : Measure several windows and age milestones.

    Notes
    -----
    Bare window and now values are in Gyr. The default now is the snapshot
    time. The interval includes both endpoints and uses the requested width.
    Supply the initial mass field explicitly when named differently. Using
    mass_field="mass" intentionally weights by surviving mass. Negative
    formation times are excluded. Set specific=True to divide by the current
    stellar mass and return a rate in inverse years, NaN at zero mass.

    Examples
    --------
    Use stars with massform and tform and a snapshot time of 1 Gyr. One star formed 1e7
    Msol in the last 100 Myr.

    >>> from pynbodyext.properties import StarFormationRate
    >>> import numpy as np
    >>> rate = StarFormationRate("100 Myr")(stars)
    >>> assert np.isclose(rate.in_units("Msol yr^-1"), 0.1)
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
        """Average recent stellar birth mass per unit time and optionally divide by current stellar mass."""
        stars = sim.star
        now, birth, formed = _population(stars, params.now, params.time_field, params.mass_field)
        rate = _recent(now, birth, formed, params.window).sum()
        if params.specific:
            mass = gas_scalar(stars, "mass", "Msol")[birth >= 0].sum() if len(stars) else 0
            return SimArray(rate / mass if mass > 0 else np.nan, "yr^-1")
        return SimArray(rate, "Msol yr^-1")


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
        ``.run(sim).value`` returns time bins contain count, formed_mass, sfr, cumulative_mass and
        cumulative_fraction. Both axes include the final right edge.
        t10, t50 and t90 give the earliest formation times (Gyr) reaching
        those fractions of the mass within the histogram. Burstiness is
        the duration-weighted standard deviation of binned SFR divided by
        its mean. The recent_sfr and recent_ssfr arrays and current
        stellar_mass use all nonnegative birth times independently of
        the histogram limits. Rates use Msol/yr or 1/yr, masses use Msol.
        A supplied radial axis precedes the time or window axis.
        Empty bins have zero totals. Undefined ratios and times are NaN.

    See Also
    --------
    StarFormationRate : Request just one recent rate.

    Notes
    -----
    Stars are assigned by present membership and position. Accreted
    populations contribute, and formation radii cannot be inferred.

    Examples
    --------
    Use stars with massform and tform. One formed 1e7 Msol in the last 100 Myr at
    snapshot time 1 Gyr.

    >>> from pynbodyext.properties import StarFormationHistory
    >>> import numpy as np
    >>> history = StarFormationHistory([0, 1], windows=["100 Myr"])(stars)
    >>> assert np.isclose(history["recent_sfr"][0], 0.1)
    """

    signature_name = "pynbodyext.properties.StarFormationHistory"

    time_edges: Param[Any] = Param(target_units="Gyr")
    windows: Param[Any] = Param(default=("10 Myr", "50 Myr", "100 Myr", "500 Myr"), target_units="Gyr", kw_only=True)
    radial_edges: Param[Any] = Param(default=None, target_units="kpc", kw_only=True)
    mass_field: str = Param.static(default="massform", kw_only=True)
    time_field: str = Param.static(default="tform", kw_only=True)
    now: Param[Any] = Param(default=None, target_units="Gyr", kw_only=True)

    def __post_init__(self) -> None:
        for name in ("time_edges", "windows", "radial_edges"):
            freeze_axis(self, name, preserve_inline=True)
        _check_names(self.mass_field, self.time_field)

    def resolve_params(self, runtime: CalcRuntime) -> dict[str, Any]:
        """Resolve formation time bins and window durations in Gyr and optional annulus edges in kpc."""
        values = super().resolve_params(runtime)
        for name, target in (("time_edges", "Gyr"), ("windows", "Gyr"), ("radial_edges", "kpc")):
            _resolve_sequence(runtime, values, name, target)
        return values

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, Any]:
        """Bin stellar birth masses by formation time and measure rates over the requested recent windows."""
        stars = sim.star
        now, birth, formed = _population(stars, params.now, params.time_field, params.mass_field)
        axis = stellar_axis("time_edges", params.time_edges)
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
            radial = stellar_axis("radial_edges", params.radial_edges)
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


@PropertyBase.dataclass
class StarFormationLaw(PropertyBase[dict[str, Any]]):
    """Gas and SFR surface densities and depletion times in a shared grid.

    Parameters
    ----------
    bins : Bin1D or BinND
        Cylindrical rings or a two-axis Cartesian projection.
    window : time or calculator, keyword-only, default 100 Myr
        Positive averaging duration. Bare numbers use Gyr.
    gas_sfr_field : str, keyword-only, optional
        Stored instantaneous gas star formation rate in mass per time.
    mass_field : str, keyword-only, default massform
        Initial stellar mass field used to sum newly formed mass.
    time_field : str, keyword-only, default tform
        Stellar formation time field.
    now : time, keyword-only, optional
        Reference time in Gyr, snapshot time if omitted.

    Returns
    -------
    dict
        ``.run(sim).value`` contains gas and SFR surface densities and depletion
        times in the shape of the projected grid.

    See Also
    --------
    StarFormationRate : Compute the aperture-integrated stellar rate.

    Notes
    -----
    Supply bins on the full selection using one rxy axis or two distinct
    Cartesian axes. Choose the frame and depth before the measurement.
    The recent rate uses the same arguments as StarFormationRate. Set
    gas_sfr_field to include a separate instantaneous gas estimate.

    Outputs include gas_mass in Msol, area in kpc², gas_surface_density
    in Msol/pc², sfr in Msol/yr, sfr_surface_density in Msol/yr/kpc² and
    depletion_time in Gyr. The optional gas_sfr, gas_sfr_surface_density
    and gas_depletion_time use the same units. Empty totals are zero.
    Depletion times are NaN where the corresponding SFR is zero.

    Examples
    --------
    Let sim contain gas and stars within 4 kpc in the xy plane. One star formed 1e7 Msol
    in the last 100 Myr.

    >>> from pynbodyext.properties import StarFormationLaw
    >>> from pynbodyext.calculate import Bin1D
    >>> import numpy as np
    >>> rings = Bin1D("rxy", edges=[0, 2, 4])
    >>> law = StarFormationLaw(rings)(sim)
    >>> assert np.isclose(law["sfr"].sum(), 0.1)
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
        """Measure gas and star formation rate surface densities and depletion times on a common grid."""
        return measure(particle_inputs(params.bins), params, sim=sim)
