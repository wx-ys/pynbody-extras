"""Versioned angular momenta and chemical budgets on radial grids."""

from __future__ import annotations

from collections.abc import Mapping  # noqa: TC003 - public query annotations
from dataclasses import asdict, dataclass
from functools import cache
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from numpy.typing import ArrayLike  # noqa: TC002 - public spin annotation

from pynbodyext.calculate.bins._adapters.stellar import _LOG_FIELDS, _MOMENTUM, _NORTH, _from_components, _reference
from pynbodyext.calculate.bins._measurements import _abundance, _spin
from pynbodyext.calculate.bins._particle_inputs import ParticleColumn, particle_kernel
from pynbodyext.calculate.bins.arrays import BinsArray  # noqa: TC001 - public query annotations
from pynbodyext.calculate.bins.extensions import BinQuery, derived
from pynbodyext.calculate.bins.science import query_factory

if TYPE_CHECKING:
    from collections.abc import Callable

    import numpy as np
    from pynbody.array import SimArray

    from pynbodyext.calculate.bins._particle_inputs import ParticleInputs


_VECTORS = ("angular_momentum", "specific_angular_momentum")
_SPIN_COLUMNS = ("count", "mass", *(f"{name}_{axis}" for name in _VECTORS for axis in "xyz"))


@dataclass(frozen=True)
class SpinQueries:
    """Angular momenta in the current frame. Only angle and retrograde fraction use the reference."""

    count: BinQuery[BinsArray]
    mass: BinQuery[BinsArray]
    angular_momentum_x: BinQuery[BinsArray]
    angular_momentum_y: BinQuery[BinsArray]
    angular_momentum_z: BinQuery[BinsArray]
    specific_angular_momentum_x: BinQuery[BinsArray]
    specific_angular_momentum_y: BinQuery[BinsArray]
    specific_angular_momentum_z: BinQuery[BinsArray]
    angle_deg: BinQuery[BinsArray]
    retrograde_fraction: BinQuery[BinsArray]


@query_factory
def spin(reference: ArrayLike = _NORTH) -> SpinQueries:
    """Select angular momentum components on r or rxy shells.

    Use ``grid.gas[grid.queries.spin(reference=(0, 0, 1)).angle_deg]`` for
    the gas spin angle to +z. Only negative projected particle spins count
    towards the retrograde mass fraction. Supply a vector in the current frame.
    """
    direction = _reference(reference)
    return SpinQueries(
        **{key: _spin_column(key)() for key in _SPIN_COLUMNS},
        angle_deg=_spin_column("angle_deg")(reference=direction),
        retrograde_fraction=_spin_column("retrograde_fraction")(reference=direction),
    )


def _moments(bins: ParticleInputs, reference: tuple[float, float, float] = _NORTH) -> dict[str, Any]:
    return bins.queries.group(("spin", reference), lambda: _spin.measure(bins.sim, bins, reference))


@cache
def _spin_column(key: str) -> Callable[..., BinQuery[BinsArray]]:
    if key == "angle_deg":
        return derived(name="spin_angle_deg", version=1, ndim=1, axis=("r", "rxy"), requires=_MOMENTUM)(_spin_angle)
    if key == "retrograde_fraction":
        return derived(
            name="spin_retrograde_fraction",
            version=1,
            ndim=1,
            axis=("r", "rxy"),
            particles=("pos", "vel", "mass"),
            raw=True,
        )(_retrograde)

    @derived(name=f"spin_{key}", version=1, ndim=1, axis=("r", "rxy"), particles=("pos", "vel", "mass"), raw=True)
    @particle_kernel
    def column(bins: ParticleInputs) -> np.ndarray:
        values = _moments(bins)
        vector, _, component = key.rpartition("_")
        if vector in _VECTORS:
            return values[vector][:, "xyz".index(component)]
        return values[key]

    return column


def _spin_angle(columns: Any, *, reference: tuple[float, float, float] = _NORTH) -> SimArray:
    return _from_components(columns, reference)


@particle_kernel
def _retrograde(bins: ParticleInputs, *, reference: tuple[float, float, float] = _NORTH) -> np.ndarray:
    return _moments(bins, reference)["retrograde_fraction"]


_CHEM_COLUMNS = (
    "count",
    "numerator_mass",
    "denominator_mass",
    "weight",
    "number_ratio",
    "log_abundance",
    "relative_abundance",
)
_SOURCES = ("source_mass", "source_fraction")


@dataclass(frozen=True)
class AbundanceQueries:
    """One chemical budget with optional solar normalization and enrichment channels."""

    count: BinQuery[BinsArray]
    numerator_mass: BinQuery[BinsArray]
    denominator_mass: BinQuery[BinsArray]
    weight: BinQuery[BinsArray]
    number_ratio: BinQuery[BinsArray]
    log_abundance: BinQuery[BinsArray]
    relative_abundance: BinQuery[BinsArray]
    source_mass: Mapping[str, BinQuery[BinsArray]]
    source_fraction: Mapping[str, BinQuery[BinsArray]]


@dataclass(frozen=True)
class _Budget:
    numerator: str
    denominator: str
    atomic_masses: tuple[float, float] | None
    solar_ratio: float | None
    weight_field: str
    source_fields: tuple[str, ...]

    def __post_init__(self) -> None:
        _abundance.validate(self)
        if self.atomic_masses is not None:
            object.__setattr__(self, "atomic_masses", tuple(map(float, self.atomic_masses)))
        if self.solar_ratio is not None:
            object.__setattr__(self, "solar_ratio", float(self.solar_ratio))


@query_factory
def abundance(
    numerator: str,
    denominator: str,
    *,
    atomic_masses: tuple[float, float] | None = None,
    solar_ratio: float | None = None,
    weight_field: str = "mass",
    source_fields: tuple[str, ...] = (),
) -> AbundanceQueries:
    """Select a number ratio and its constituent element budgets on r or rxy shells.

    Use ``chem = grid.queries.abundance("O", "H")`` and
    ``grid.gas[chem.log_abundance]`` for 12 + log10(O/H). The ratio uses
    weighted totals of mass fractions and the specified atomic masses.
    Relative abundance requires a solar number ratio. Enrichment fractions
    such as ``chem.source_fraction["O_II"]`` always use actual element mass.
    """
    params = asdict(_Budget(numerator, denominator, atomic_masses, solar_ratio, weight_field, source_fields))

    def sources(key: str) -> Mapping[str, BinQuery[BinsArray]]:
        return MappingProxyType({field: _chemical_column(key)(source=field, **params) for field in source_fields})

    return AbundanceQueries(
        **{key: _chemical_column(key)(**params) for key in _CHEM_COLUMNS},
        source_mass=sources("source_mass"),
        source_fraction=sources("source_fraction"),
    )


@cache
def _chemical_column(key: str) -> Callable[..., BinQuery[BinsArray]]:
    @derived(
        name=_LOG_FIELDS.get(key, f"abundance_{key}"),
        version=1,
        ndim=1,
        axis=("r", "rxy"),
        particles=("mass",),
        raw=True,
        hidden=True,
    )
    @particle_kernel
    def column(
        bins: ParticleInputs,
        *,
        numerator: str = "",
        denominator: str = "",
        atomic_masses: tuple[float, float] | None = None,
        solar_ratio: float | None = None,
        weight_field: str = "mass",
        source_fields: tuple[str, ...] = (),
        source: str | None = None,
    ) -> ParticleColumn:
        params = _Budget(numerator, denominator, atomic_masses, solar_ratio, weight_field, source_fields)
        if key == "relative_abundance" and solar_ratio is None:
            raise ValueError("Relative abundance requires a solar_ratio.")
        if (key in _SOURCES and source not in source_fields) or (key not in _SOURCES and source is not None):
            raise ValueError("Select an enrichment channel from source_fields for each source column.")
        values = bins.queries.group(("abundance", params), lambda: _abundance.measure(bins.sim, bins, params))
        field = values[key] if source is None else values[key][source]
        return ParticleColumn(field, provenance={"profile_definition": values["profile_definition"]})

    return column


@cache
def register() -> None:
    """Register each scalar component once, keeping element-specific names out of completion."""
    for key in (*_SPIN_COLUMNS, "angle_deg", "retrograde_fraction"):
        _spin_column(key)
    for key in (*_CHEM_COLUMNS, *_SOURCES):
        _chemical_column(key)
