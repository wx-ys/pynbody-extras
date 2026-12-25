"""Common-member extrema on live grids, including unsigned particle IDs."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from typing import TYPE_CHECKING

from pynbodyext.calculate.bins._particle_inputs import particle_kernel
from pynbodyext.calculate.bins.arrays import BinsArray  # noqa: TC001 - public ExtremaQueries annotations
from pynbodyext.calculate.bins.extensions import BinQuery, derived
from pynbodyext.calculate.bins.extrema import _measure
from pynbodyext.calculate.bins.science import query_factory
from pynbodyext.kernels.extrema import _gather, _integer_column
from pynbodyext.kernels.values import _reject_masked
from pynbodyext.util._integers import is_integer
from pynbodyext.util._particle_fields import particle_column

if TYPE_CHECKING:
    from collections.abc import Callable

    import numpy as np

    from pynbodyext.calculate.bins._particle_inputs import ParticleInputs


_COLUMNS = ("group_id", "index", "valid", "tie_count", "value")


def _name(field: str) -> None:
    if not isinstance(field, str) or not field.strip():
        raise ValueError("Use a nonempty particle field name.")


def _validate(target: str, mode: str) -> None:
    _name(target)
    if mode not in ("min", "max"):
        raise ValueError("Supply mode 'min' or 'max'.")


def _component(component: int | None) -> int | None:
    if component is None:
        return None
    if not is_integer(component, 0):
        raise ValueError("A vector component must be a nonnegative integer.")
    return int(component)


@dataclass(frozen=True)
class ExtremaQueries:
    """One scalar extremum and companion fields aligned with the winning members."""

    field: str
    mode: str
    id_field: str | None
    group_id: BinQuery[BinsArray]
    index: BinQuery[BinsArray]
    valid: BinQuery[BinsArray]
    tie_count: BinQuery[BinsArray]
    value: BinQuery[BinsArray]

    @property
    def id(self) -> BinQuery[BinsArray]:
        """Original integer particle ID, with zero as placeholder in invalid cells."""
        if self.id_field is None:
            raise ValueError("Choose id_field to request a particle ID.")
        return _column("id")(target=self.field, mode=self.mode, companion=self.id_field)

    def sample(self, field: str, *, component: int | None = None) -> BinQuery[BinsArray]:
        """Sample another scalar or one zero-based vector component at these same extrema."""
        _name(field)
        if field == self.field and component is None:
            return self.value
        if field == self.id_field and component is None:
            return self.id
        return _column("sample")(target=self.field, mode=self.mode, companion=field, component=_component(component))


@query_factory
def extrema(field: str, *, mode: str = "max", id_field: str | None = "iord") -> ExtremaQueries:
    """Find a finite min or max in each cell, keeping the first member in input order on ties.

    Use ``peak = grid.queries.extrema("rho")`` and
    ``grid[peak.sample("vel", component=0)]`` for the x velocity of the
    densest particle. Indices refer to the current view. Empty cells have
    index -1, zero integer samples and NaN floating samples. Consult
    ``grid[peak.valid]`` to distinguish missing members from ID zero.
    Only requesting an ID or companion reads the corresponding particle field.
    """
    _validate(field, mode)
    if id_field is not None:
        _name(id_field)
    return ExtremaQueries(field, mode, id_field, **{key: _column(key)(target=field, mode=mode) for key in _COLUMNS})


def _sample(bins: ParticleInputs, index: np.ndarray, key: str, field: str) -> np.ndarray:
    if key == "id":
        with bins.sim.lazy_derive_off:
            ids = bins.sim[field]
        _reject_masked(ids)
        column = _integer_column(ids, "ids")
    else:
        column = particle_column(bins.sim, field)
    return _gather(column, index, len(bins.sim))


def _select(values: np.ndarray, ndim: int, component: int | None) -> np.ndarray:
    if component is None:
        if values.ndim != ndim:
            raise ValueError("Select a component of a vector companion.")
        return values
    if values.ndim != ndim + 1 or component >= values.shape[-1]:
        raise ValueError("Choose an existing component of a vector companion.")
    return values[..., component]


@cache
def _column(key: str) -> Callable[..., BinQuery[BinsArray]]:
    @derived(name=f"extrema_{key}", version=1, raw=True, hidden=True)
    @particle_kernel
    def measure(
        bins: ParticleInputs, *, target: str = "", mode: str = "max", companion: str = "", component: int | None = None
    ) -> np.ndarray:
        _validate(target, mode)
        if key in ("id", "sample"):
            _name(companion)
        elif companion:
            raise ValueError("Only samples and IDs accept a companion field.")
        if component is not None and key != "sample":
            raise ValueError("Only a companion sample accepts a component.")
        component = _component(component)
        group = ("extrema", target, mode)
        result = bins.queries.group(group, lambda: _measure(bins, target, mode))
        if key in _COLUMNS:
            # Keep the internal winner table independent of writable public arrays.
            return result[key].copy() if key == "index" else result[key]
        values = bins.queries.group((*group, key, companion), lambda: _sample(bins, result["index"], key, companion))
        return _select(values, bins.ndim, component)

    return measure


@cache
def register() -> None:
    """Register parameterized extrema on ordinary particle grids of any dimension."""
    for key in (*_COLUMNS, "id", "sample"):
        _column(key)
