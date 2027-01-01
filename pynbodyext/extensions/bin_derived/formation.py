"""Star formation law on physical annuli or Cartesian pixels."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from pynbodyext.calculate.bins._column_docs import ColumnGroup, column_metadata
from pynbodyext.calculate.bins._groups import column_names, register_columns, requests
from pynbodyext.calculate.bins._measurements._formation import _projected, measure
from pynbodyext.calculate.bins._projection import CARTESIAN_PLANES
from pynbodyext.calculate.bins.arrays import BinsArray  # noqa: TC001 - public result annotations
from pynbodyext.calculate.bins.extensions import BinQuery  # noqa: TC001 - public result annotations
from pynbodyext.calculate.bins.science import query_factory
from pynbodyext.util._particle_fields import check_field_names as _check_names
from pynbodyext.util._stellar_inputs import _time
from pynbodyext.util.arrays import scalar_in_units as _scalar

if TYPE_CHECKING:
    from pynbodyext.calculate.bins.measurements import ParticleInputs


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

    gas_mass: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Sum gas mass in each projected bin of the star formation measurement.",
            "Sum current gas mass in each projected cell in Msol, independent of its star formation activity.",
        )
    )
    gas_surface_density: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Divide gas mass by projected bin area in solar masses per square parsec.",
            "Divide gas mass by physical projected area, converting the result to Msol/pc².",
        )
    )
    sfr: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Estimate the recent star formation rate from stellar birth mass within a specified time window.",
            "Sum stellar birth masses formed within the window and divide by its full duration in years "
            "to obtain Msol/yr.",
        )
    )
    sfr_surface_density: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Divide the recent stellar birth rate by the projected area of each bin.",
            "Divide recent stellar birth mass by the full window duration and physical area, in Msol yr⁻¹ kpc⁻².",
        )
    )
    depletion_time: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Divide gas mass by the recent stellar birth rate to estimate depletion time in Gyr.",
            "Divide current gas mass by recent stellar birth mass per unit time. Convert the ratio to "
            "Gyr. A zero rate gives NaN.",
        )
    )
    gas_sfr: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Sum instantaneous star formation rates from the supplied gas field in each projected bin.",
            "Sum instantaneous rates from gas_sfr_field in each cell in Msol/yr without a stellar age window.",
        )
    )
    gas_sfr_surface_density: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Divide the instantaneous gas star formation rate by the projected area of each bin.",
            "Divide summed instantaneous gas rates by physical area in Msol yr⁻¹ kpc⁻².",
        )
    )
    gas_depletion_time: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Divide gas mass by the instantaneous gas star formation rate to estimate depletion time in Gyr.",
            "Divide current gas mass by the sum of instantaneous rates in gas_sfr_field and convert to "
            "Gyr. A zero rate gives NaN.",
        )
    )


_NAMES = column_names(StarFormationQueries)


@query_factory
def star_formation(
    *,
    window: float | str = "100 Myr",
    gas_sfr_field: str | None = None,
    mass_field: str = "massform",
    time_field: str = "tform",
    now: float | str | None = None,
) -> StarFormationQueries:
    """Compare recent stellar birth rates with optional instantaneous gas rates and depletion times.

    Parameters
    ----------
    window : float or str, optional
        Recent star formation interval ending at now, defaulting to 100 Myr.
    gas_sfr_field : str, optional
        Instantaneous gas star formation rate in Msol/yr. Required for the instantaneous rate
        and depletion time.
    mass_field : str, optional
        Stellar birth mass field, defaulting to massform.
    time_field : str, optional
        Stellar formation time field, defaulting to tform.
    now : float or str, optional
        Observation time. Omit to use the snapshot clock.

    Returns
    -------
    StarFormationQueries
        Projected gas masses, recent stellar rates, surface densities and depletion times with
        optional instantaneous gas rates.

    See Also
    --------
    Bin1D : Define a bin axis before constructing a query.

    Notes
    -----
    Sum birth masses for nonnegative formation times in the recent closed interval and
    divide by the full window and projected bin area for Msol yr^-1 kpc^-2. Bare times use
    Gyr. Instantaneous gas rates require a separate gas_sfr_field. The depletion time
    divides gas mass by the chosen rate. Use projected annuli or Cartesian pixels for both
    families.

    Examples
    --------
    Build a deferred field. Call plan(sim) after checking the selection, units and input fields.

    >>> from pynbodyext.calculate import Bin1D
    >>> grid = Bin1D("x", edges=[0, 1, 2]) @ Bin1D("y", edges=[0, 1, 2])
    >>> key = grid.queries.star_formation(window="100 Myr", now=5.0).sfr_surface_density
    >>> plan = grid[key]
    >>> assert grid.queries.describe(key)["available"] and callable(plan)
    """
    settings = _Options(
        window=_scalar(window, "Gyr", "window"),
        gas_sfr_field=gas_sfr_field,
        mass_field=mass_field,
        time_field=time_field,
        now=None if now is None else _scalar(now, "Gyr", "now"),
    )
    return requests(StarFormationQueries, _NAMES, settings)


def _gas_only(bins: ParticleInputs, params: _Options) -> dict[str, Any]:
    return measure(bins, params, stellar=False)


def _recent_stars(bins: ParticleInputs, params: _Options) -> dict[str, Any]:
    return measure(bins, params, instantaneous=False)


def register() -> None:
    # Instantaneous gas diagnostics need neither formation fields nor a snapshot clock.
    for gas, kernel in ((False, _recent_stars), (True, _gas_only)):
        names = {k: v for k, v in _NAMES.items() if k.startswith("gas_") == gas}
        register_columns(
            names,
            _Options,
            kernel,
            version=1 if gas else 2,
            condition=_projected,
            coordinates=(("rxy",), *CARTESIAN_PLANES),
            particles=("mass",),
            hidden=("gas_sfr", "gas_sfr_surface_density", "gas_depletion_time"),
            docs=ColumnGroup(
                axis="rxy",
                factory=star_formation,
                arguments='(gas_sfr_field="instant")',
                result=StarFormationQueries,
                inputs="gas masses and an instantaneous gas rate field instant in Msol/yr",
                notes="Use gas within projected annuli or Cartesian pixels. No stellar birth fields or snapshot "
                "time are needed.",
            )
            if gas
            else ColumnGroup(
                axis="rxy",
                factory=star_formation,
                arguments='(window="100 Myr", now="1 Gyr")',
                result=StarFormationQueries,
                inputs="gas masses plus stellar birth masses massform and formation times tform at observation time "
                "1 Gyr",
                notes="Use the same projected annuli or Cartesian pixels for gas and stars. Recent rates include "
                "both endpoints of the time window and reject negative formation times.",
            ),
        )
