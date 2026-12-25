"""Thermal and emission-weighted observables from hot gas."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from pynbodyext.calculate.bins._groups import register_columns, requests
from pynbodyext.calculate.bins._measurements._spectroscopy import inputs, measure
from pynbodyext.calculate.bins._projection import CARTESIAN_PLANES, _grid, cartesian
from pynbodyext.calculate.bins.arrays import BinsArray  # noqa: TC001 - public result annotations
from pynbodyext.calculate.bins.extensions import BinQuery  # noqa: TC001 - public result annotations
from pynbodyext.calculate.bins.science import query_factory
from pynbodyext.util.arrays import scalar_in_units as _scalar

if TYPE_CHECKING:
    from pynbodyext.calculate.bins._particle_inputs import ParticleInputs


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


@query_factory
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


def _maps(grid: ParticleInputs, params: _Options) -> dict[str, Any]:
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
