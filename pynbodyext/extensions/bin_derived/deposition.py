"""Versioned conservative scalar deposition on a Cartesian grid."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from itertools import permutations
from typing import TYPE_CHECKING, Any

from pynbodyext.calculate.bins._measurements._deposition import deposit_fields, validate_options
from pynbodyext.calculate.bins._particle_inputs import particle_kernel
from pynbodyext.calculate.bins._sph.geometry import SPATIAL
from pynbodyext.calculate.bins.arrays import BinsArray
from pynbodyext.calculate.bins.extensions import BinQuery, _request, derived
from pynbodyext.calculate.bins.registries import DEFAULT_REGISTRY
from pynbodyext.calculate.bins.science import query_factory

if TYPE_CHECKING:
    import numpy as np

    from pynbodyext.calculate.bins._particle_inputs import ParticleInputs

_Column = BinQuery[BinsArray]
_COORDINATES = tuple(axes for ndim in (1, 2, 3) for axes in permutations(SPATIAL, ndim))


@dataclass(frozen=True)
class DepositQueries:
    """One deposition and its physical cell measure, density or weight."""

    values: _Column
    cell_measure: _Column
    _density: _Column | None
    _weight: _Column | None

    @property
    def density(self) -> _Column:
        """Deposited sum divided by physical length, area or volume."""
        if self._density is None:
            raise ValueError("A weighted mean has no deposited density. Select its weight instead.")
        return self._density

    @property
    def weight(self) -> _Column:
        """Deposited denominator of a weighted mean."""
        if self._weight is None:
            raise ValueError("A deposited sum has no weight. Set weight_field for a weighted mean.")
        return self._weight


@query_factory
def deposit(
    field: str = "mass",
    *,
    method: str = "cic",
    weight_field: str | None = None,
    field_units: str | None = None,
    smooth_field: str = "smooth",
    periodic: bool = False,
) -> DepositQueries:
    """Select sums or weighted means with NGP, CIC or normalized SPH deposition.

    NGP uses cell membership. CIC distributes to adjacent centres. SPH
    distributes to centres within twice the smoothing length in 2D or 3D,
    falling back to CIC for unresolved kernels. By default only centres
    inside the grid contribute. With periodic=True all centres wrap into
    the grid. Use ParticleDeposit for vector and tensor fields.
    """
    validate_options(method, periodic)
    params = {
        "field": field,
        "method": method,
        "weight_field": weight_field,
        "field_units": field_units,
        "smooth_field": smooth_field,
        "periodic": periodic,
    }

    def query(name: str) -> _Column:
        spec = DEFAULT_REGISTRY.definition("deposit_" + name)
        if spec is None:
            raise ValueError(f"Missing deposit query: deposit_{name}")
        return _request(spec, params)

    return DepositQueries(
        query("values"),
        query("cell_measure"),
        query("density") if weight_field is None else None,
        query("weight") if weight_field is not None else None,
    )


def _continuous(grid: Any) -> bool:
    return all(axis.is_continuous for axis in grid.axes)


def _register(name: str) -> None:
    @derived(
        name="deposit_" + name,
        version=1,
        coordinates=_COORDINATES,
        condition=_continuous,
        particles=("pos",),
        raw=True,
        method_parameter="method",
    )
    @particle_kernel
    def column(
        grid: ParticleInputs,
        *,
        field: str = "mass",
        method: str = "cic",
        weight_field: str | None = "mass" if name == "weight" else None,
        field_units: str | None = None,
        smooth_field: str = "smooth",
        periodic: bool = False,
    ) -> np.ndarray:
        validate_options(method, periodic)
        if (name == "density" and weight_field is not None) or (name == "weight" and weight_field is None):
            raise ValueError(f"deposit_{name} is incompatible with weight_field={weight_field!r}.")
        return grid.queries.group(
            ("deposit", field, method, weight_field, field_units, smooth_field, periodic),
            lambda: deposit_fields(
                grid,
                field=field,
                method=method,
                weight_field=weight_field,
                field_units=field_units,
                smooth_field=smooth_field,
                periodic=periodic,
                scalar_only=True,
            ),
        )[name]


@cache
def register() -> None:
    for name in ("values", "cell_measure", "density", "weight"):
        _register(name)
