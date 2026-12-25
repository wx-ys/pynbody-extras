"""Spherical pressure support and circumgalactic gas budgets on half-open shells."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import numpy as np
from pynbody import units

from pynbodyext.calculate.bins._groups import register_columns, requests
from pynbodyext.calculate.bins._measurements._freefall import _shells, shell_geometry
from pynbodyext.calculate.bins._measurements._gas_maps import temperature_cuts as _cuts
from pynbodyext.calculate.bins._measurements._halo import measure_cgm, measure_equilibrium, validate_equilibrium
from pynbodyext.calculate.bins.arrays import BinsArray  # noqa: TC001 - public result annotations
from pynbodyext.calculate.bins.extensions import BinQuery  # noqa: TC001 - public result annotations
from pynbodyext.calculate.bins.science import query_factory
from pynbodyext.util._particle_fields import check_field_names as _check_names
from pynbodyext.util.arrays import scalar_in_units as _scalar

if TYPE_CHECKING:
    from pynbodyext.calculate.bins.result import BinNDResult


@dataclass(frozen=True)
class EquilibriumQueries:
    """Enclosed mass, pressure support and optional gas cooling diagnostics."""

    radius: BinQuery[BinsArray]
    enclosed_mass: BinQuery[BinsArray]
    enclosed_gas_mass: BinQuery[BinsArray]
    enclosed_stellar_mass: BinQuery[BinsArray]
    gas_mass: BinQuery[BinsArray]
    density: BinQuery[BinsArray]
    pressure: BinQuery[BinsArray]
    baryon_fraction: BinQuery[BinsArray]
    baryon_retention: BinQuery[BinsArray]
    midpoint_mass: BinQuery[BinsArray]
    pressure_gradient: BinQuery[BinsArray]
    hydrostatic_mass: BinQuery[BinsArray]
    pressure_support: BinQuery[BinsArray]
    free_fall_time: BinQuery[BinsArray]
    cooling_time: BinQuery[BinsArray]
    cooling_mass_fraction: BinQuery[BinsArray]
    cooling_to_free_fall: BinQuery[BinsArray]


@dataclass(frozen=True)
class CGMPhaseQueries:
    """Budget and thermodynamic fields for one temperature interval."""

    count: BinQuery[BinsArray]
    mass: BinQuery[BinsArray]
    volume: BinQuery[BinsArray]
    mass_fraction: BinQuery[BinsArray]
    volume_fraction: BinQuery[BinsArray]
    emission_measure: BinQuery[BinsArray]
    temperature: BinQuery[BinsArray]
    entropy: BinQuery[BinsArray]
    cooling_time: BinQuery[BinsArray]
    cooling_mass_fraction: BinQuery[BinsArray]


@dataclass(frozen=True)
class CGMQueries:
    """One group of columns per phase, in increasing order of temperature."""

    phases: tuple[CGMPhaseQueries, ...]


def _check_cooling(time: str | None, rate: str | None) -> None:
    if time is not None and rate is not None:
        raise ValueError("Specify only one of cooling_time_field and cooling_rate_field.")
    for field in (time, rate):
        if field is not None:
            _check_names(field)


@dataclass(frozen=True, kw_only=True)
class _Equilibrium:
    cosmic_baryon_fraction: float | None = None
    pressure_field: str | None = None
    mean_molecular_weight: float | None = None
    temperature_field: str = "temp"
    gamma: float = 5.0 / 3.0
    thermal_field: str = "u"
    cooling_time_field: str | None = None
    cooling_rate_field: str | None = None

    def __post_init__(self) -> None:
        _check_cooling(self.cooling_time_field, self.cooling_rate_field)
        validate_equilibrium(self)


@dataclass(frozen=True, kw_only=True)
class _CGM:
    temperature_cuts: tuple[float, ...] = ()
    temperature_field: str = "temp"
    electron_field: str = "ne"
    hydrogen_field: str = "nH"
    cooling_time_field: str | None = None
    cooling_rate_field: str | None = None
    thermal_field: str = "u"
    phase: int = 0

    def __post_init__(self) -> None:
        _check_cooling(self.cooling_time_field, self.cooling_rate_field)
        _check_names(self.temperature_field, self.electron_field, self.hydrogen_field, self.thermal_field)
        _cuts(self.temperature_cuts)
        if type(self.phase) is not int or not 0 <= self.phase <= len(self.temperature_cuts):
            raise ValueError("Choose one temperature phase.")


_EQ = {key: "equilibrium_" + key for key in EquilibriumQueries.__annotations__}
_PHASE = {key: "cgm_" + key for key in CGMPhaseQueries.__annotations__}


@query_factory
def equilibrium(
    *,
    cosmic_baryon_fraction: float,
    pressure_field: str | None = None,
    mean_molecular_weight: float | None = None,
    temperature_field: str = "temp",
    gamma: float = 5.0 / 3.0,
    thermal_field: str = "u",
    cooling_time_field: str | None = None,
    cooling_rate_field: str | None = None,
) -> EquilibriumQueries:
    """Request pressure support and baryon retention on continuous half-open r shells.

    The total mass strictly inside each upper edge includes all selected families.
    The pressure gradient and local free-fall time use physical shell midpoints.
    Set include_rightmost=False on the radial axis.
    """
    options = _Equilibrium(
        cosmic_baryon_fraction=cosmic_baryon_fraction,
        pressure_field=pressure_field,
        mean_molecular_weight=mean_molecular_weight,
        temperature_field=temperature_field,
        gamma=gamma,
        thermal_field=thermal_field,
        cooling_time_field=cooling_time_field,
        cooling_rate_field=cooling_rate_field,
    )
    return requests(EquilibriumQueries, _EQ, options)


@query_factory
def cgm(
    *,
    temperature_cuts: Any = (),
    temperature_field: str = "temp",
    electron_field: str = "ne",
    hydrogen_field: str = "nH",
    cooling_time_field: str | None = None,
    cooling_rate_field: str | None = None,
    thermal_field: str = "u",
) -> CGMQueries:
    """Select gas phase columns on continuous r shells with include_rightmost=False.

    Use a gas-only view. Bare cuts are in K, with ties assigned to the hotter
    phase. Mass and volume fractions use all gas in each shell as denominator.
    """
    if units.has_units(temperature_cuts):
        temperature_cuts = temperature_cuts.in_units("K")
    if np.ndim(temperature_cuts) != 1:
        raise ValueError("temperature_cuts must be a one-dimensional sequence.")
    cuts = tuple(_scalar(v, "K", "temperature_cuts") for v in temperature_cuts)
    options = _CGM(
        temperature_cuts=cuts,
        temperature_field=temperature_field,
        electron_field=electron_field,
        hydrogen_field=hydrogen_field,
        cooling_time_field=cooling_time_field,
        cooling_rate_field=cooling_rate_field,
        thermal_field=thermal_field,
    )
    return CGMQueries(tuple(requests(CGMPhaseQueries, _PHASE, replace(options, phase=i)) for i in range(len(cuts) + 1)))


def _equilibrium(grid: BinNDResult, params: _Equilibrium) -> dict[str, Any]:
    edges, membership = shell_geometry(grid)
    gas = grid.sim.gas
    return measure_equilibrium(grid.sim, params, edges, gas_membership=membership[gas.get_index_list(grid.sim)])


def _all_phases(grid: BinNDResult, params: _CGM) -> dict[str, Any]:
    edges, membership = shell_geometry(grid)
    return measure_cgm(grid.sim, params, grid.axes[0], edges, _cuts(params.temperature_cuts), membership=membership)


def _phase(grid: BinNDResult, params: _CGM) -> dict[str, Any]:
    # Partition once per gas selection and set of cuts, independently of the
    # phase and of the number of scalar columns the user actually selects.
    base = replace(params, phase=0)
    maps = grid.queries.group((_all_phases, base), lambda: _all_phases(grid, base))
    return {key: maps[key][:, params.phase] for key in _PHASE if key in maps}


def register() -> None:
    register_columns(
        _EQ,
        _Equilibrium,
        _equilibrium,
        version=1,
        ndim=1,
        axis=("r",),
        condition=_shells,
        particles=("pos", "mass"),
        hidden=tuple(_EQ),
    )
    register_columns(
        _PHASE,
        _CGM,
        _phase,
        version=1,
        ndim=1,
        axis=("r",),
        condition=_shells,
        particles=("pos", "mass", "rho"),
        hidden=("cooling_time", "cooling_mass_fraction"),
    )
