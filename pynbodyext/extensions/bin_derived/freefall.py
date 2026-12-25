"""Spherical gravitating mass and free-fall diagnostics at particles or shell midpoints."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from pynbodyext.calculate.bins._groups import register_columns, requests
from pynbodyext.calculate.bins._measurements._freefall import _shells, evaluate, shell_geometry, validate
from pynbodyext.calculate.bins.arrays import BinsArray  # noqa: TC001 - public result annotations
from pynbodyext.calculate.bins.extensions import BinQuery  # noqa: TC001 - public result annotations
from pynbodyext.calculate.bins.science import query_factory

if TYPE_CHECKING:
    from pynbodyext.calculate.bins._particle_inputs import ParticleInputs


@dataclass(frozen=True, kw_only=True)
class _Options:
    boundary: Literal["strict", "inclusive"] = "strict"
    definition: Literal["mean_density", "local"] = "mean_density"
    cooling_time_field: str | None = None
    cooling_rate_field: str | None = None
    thermal_field: str = "u"

    def __post_init__(self) -> None:
        validate(self.boundary, self.definition)
        if self.cooling_time_field is not None and self.cooling_rate_field is not None:
            raise ValueError("Specify only one of cooling_time_field and cooling_rate_field.")
        for name in (self.thermal_field, self.cooling_time_field, self.cooling_rate_field):
            if name is not None and (not isinstance(name, str) or not name.strip()):
                raise ValueError("Cooling and thermal inputs must be nonempty field names.")
        if self.thermal_field is None:
            raise ValueError("Specify a thermal field.")


@dataclass(frozen=True)
class FreeFallQueries:
    """Gravity at shell midpoints and matched cooling measurements on gas."""

    radius: BinQuery[BinsArray]
    enclosed_mass: BinQuery[BinsArray]
    free_fall_time: BinQuery[BinsArray]
    cooling_mass_fraction: BinQuery[BinsArray]
    cooling_time: BinQuery[BinsArray]
    cooling_to_free_fall: BinQuery[BinsArray]
    paired_mass: BinQuery[BinsArray]
    mean_cooling_to_free_fall: BinQuery[BinsArray]
    ratio_of_means: BinQuery[BinsArray]


_NAMES = {key: "free_fall_" + key for key in FreeFallQueries.__annotations__}
_NAMES["free_fall_time"] = "free_fall_time"


@query_factory
def free_fall(
    *,
    boundary: Literal["strict", "inclusive"] = "strict",
    definition: Literal["mean_density", "local"] = "mean_density",
    cooling_time_field: str | None = None,
    cooling_rate_field: str | None = None,
    thermal_field: str = "u",
) -> FreeFallQueries:
    """Select spherical fields on continuous r shells with include_rightmost=False.

    Gravity uses every selected family, including mass below the first shell.
    At the arithmetic midpoint r, strict uses M(<r) and inclusive M(<=r).
    The mean-density and local squared times are pi² r³/(8 GM) and 2 r³/(GM).
    For cooling supply a gas time or a specific energy-loss rate. The mean of
    ratios and ratio of means both restrict to gas with two defined times.
    """
    options = _Options(
        boundary=boundary,
        definition=definition,
        cooling_time_field=cooling_time_field,
        cooling_rate_field=cooling_rate_field,
        thermal_field=thermal_field,
    )
    return requests(FreeFallQueries, _NAMES, options)


def _measure(grid: ParticleInputs, params: _Options) -> dict[str, Any]:
    edges, membership = shell_geometry(grid)
    return evaluate(grid.sim, params, edges, membership=membership)


def register() -> None:
    register_columns(
        _NAMES,
        _Options,
        _measure,
        version=1,
        ndim=1,
        axis=("r",),
        condition=_shells,
        particles=("pos", "mass"),
        hidden=tuple(key for key in _NAMES if key not in ("free_fall_time", "radius", "enclosed_mass")),
    )
