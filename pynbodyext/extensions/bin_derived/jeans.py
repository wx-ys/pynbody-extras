"""Per-particle Jeans scales and mass-weighted radial measurements."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from pynbodyext.calculate.bins._groups import register_columns, requests
from pynbodyext.calculate.bins._measurements._jeans import evaluate, validate
from pynbodyext.calculate.bins.arrays import BinsArray  # noqa: TC001 - public result annotations
from pynbodyext.calculate.bins.extensions import BinQuery  # noqa: TC001 - public result annotations
from pynbodyext.calculate.bins.science import query_factory
from pynbodyext.util.arrays import scalar_in_units as _scalar

if TYPE_CHECKING:
    from pynbodyext.calculate.bins._particle_inputs import ParticleInputs


@dataclass(frozen=True, kw_only=True)
class _Options:
    sound_speed_field: str = "cs"
    sound_speed_model: str = "supplied"
    dispersion_field: str | None = None
    length_field: str | None = None
    length_factor: float = 1.0
    mass_field: str | None = None
    resolution_length: float | None = None
    resolution_mass: float | None = None
    min_length_ratio: float = 1.0
    min_mass_ratio: float = 1.0

    def __post_init__(self) -> None:
        validate(self)


@dataclass(frozen=True)
class JeansQueries:
    """Gas resolution profiles on r or rxy."""

    count: BinQuery[BinsArray]
    mass: BinQuery[BinsArray]
    jeans_length: BinQuery[BinsArray]
    jeans_mass: BinQuery[BinsArray]
    length_ratio: BinQuery[BinsArray]
    mass_ratio: BinQuery[BinsArray]
    unresolved_mass_fraction: BinQuery[BinsArray]


_NAMES = {
    "count": "jeans_count",
    "mass": "jeans_gas_mass",
    "jeans_length": "jeans_length",
    "jeans_mass": "jeans_mass",
    "length_ratio": "jeans_length_ratio",
    "mass_ratio": "jeans_mass_ratio",
    "unresolved_mass_fraction": "jeans_unresolved_mass_fraction",
}


@query_factory
def jeans(
    *,
    sound_speed_field: str = "cs",
    sound_speed_model: str = "supplied",
    dispersion_field: str | None = None,
    length_field: str | None = None,
    length_factor: float = 1.0,
    mass_field: str | None = None,
    resolution_length: float | str | None = None,
    resolution_mass: float | str | None = None,
    min_length_ratio: float = 1.0,
    min_mass_ratio: float = 1.0,
) -> JeansQueries:
    """Measure Jeans scales for each gas element before mass-weighting in shells."""
    params = _Options(
        sound_speed_field=sound_speed_field,
        sound_speed_model=sound_speed_model,
        dispersion_field=dispersion_field,
        length_field=length_field,
        length_factor=length_factor,
        mass_field=mass_field,
        resolution_length=None if resolution_length is None else _scalar(resolution_length, "kpc", "resolution_length"),
        resolution_mass=None if resolution_mass is None else _scalar(resolution_mass, "Msol", "resolution_mass"),
        min_length_ratio=min_length_ratio,
        min_mass_ratio=min_mass_ratio,
    )
    return requests(JeansQueries, _NAMES, params)


def _measure(grid: ParticleInputs, params: _Options) -> dict[str, Any]:
    return evaluate(grid.sim, grid, params)["profile"]


def register() -> None:
    register_columns(_NAMES, _Options, _measure, version=1, ndim=1, axis=("r", "rxy"), particles=("mass", "rho"))
