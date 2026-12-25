"""Star formation law on physical annuli or Cartesian pixels."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from pynbodyext.calculate.bins._groups import register_columns, requests
from pynbodyext.calculate.bins._measurements._formation import _projected, measure
from pynbodyext.calculate.bins._projection import CARTESIAN_PLANES
from pynbodyext.calculate.bins.arrays import BinsArray  # noqa: TC001 - public result annotations
from pynbodyext.calculate.bins.extensions import BinQuery  # noqa: TC001 - public result annotations
from pynbodyext.calculate.bins.science import query_factory
from pynbodyext.util._particle_fields import check_field_names as _check_names
from pynbodyext.util._stellar_inputs import _time
from pynbodyext.util.arrays import scalar_in_units as _scalar

if TYPE_CHECKING:
    from pynbodyext.calculate.bins._particle_inputs import ParticleInputs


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


@query_factory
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
            version=1,
            condition=_projected,
            coordinates=(("rxy",), *CARTESIAN_PLANES),
            particles=("mass",),
            hidden=("gas_sfr", "gas_sfr_surface_density", "gas_depletion_time"),
        )
