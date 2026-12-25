"""Common-member extrema on live grids, including unsigned particle IDs."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from typing import TYPE_CHECKING

from pynbodyext.calculate.bins._column_docs import Column, ColumnGroup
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


_COLUMNS = {
    "group_id": Column(
        "Identify each grid cell by its zero-based flat bin number.",
        "Use the zero-based flat cell number in grid order to join measurements. It identifies a bin "
        "even when the bin is empty.",
    ),
    "index": Column(
        "Return the first row attaining the finite extremum or minus one for an invalid cell.",
        "The index addresses a row of the selected particle view and equals −1 if no finite candidate exists.",
    ),
    "valid": Column(
        "Flag cells containing a finite candidate for the selected minimum or maximum.",
        "The Boolean mask is true exactly when at least one assigned particle has a finite target value.",
    ),
    "tie_count": Column(
        "Count the members tied for the selected finite extremum in each cell.",
        "Count candidates equal to the chosen minimum or maximum. A cell without a finite candidate has count zero.",
    ),
    "value": Column(
        "Measure the smallest or largest finite particle value in each cell.",
        "Read the observed minimum or maximum in the target field's units. Missing floating values "
        "use NaN and missing integers use zero.",
    ),
}
_EXTRAS = {
    "id": Column(
        "Return the winning particle's integer ID, using zero as a placeholder in invalid cells.",
        "Take the exact integer particle ID at the winning index. Zero can be either a valid ID or a placeholder.",
    ),
    "sample": Column(
        "Sample a companion field or vector component on the particle that attained the extremum.",
        "Gather a companion field from the winning row without optimizing the companion. Select a "
        "zero-based component for vector fields.",
        selector='sample("temp")',
    ),
}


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

    Parameters
    ----------
    field : str
        Scalar target field used to choose one particle in each cell.
    mode : {"min", "max"}, optional
        Choose the smallest or largest finite value. Defaults to max.
    id_field : str or None, optional
        Integer particle ID field, defaulting to iord. Set None to disable ID access.

    Returns
    -------
    ExtremaQueries
        Winning values, indices, validity flags, tie counts and optional IDs or companion
        samples.

    See Also
    --------
    Bin1D : Define a bin axis before constructing a query.

    Notes
    -----
    For each cell choose the first input member attaining the minimum or maximum finite
    field value. The value retains field units. Check valid and tie_count before using the
    view-relative index. Empty cells have index -1 and zero as the particle ID placeholder.
    The query ``grid.queries.extrema("rho").sample("vel", component=0)`` selects the x
    velocity of the densest particle. Only requested ID and companion fields are read.
    Missing floating samples give NaN.

    Examples
    --------
    Build a deferred field. Call plan(sim) after checking the selection, units and input fields.

    >>> from pynbodyext.calculate import Bin1D
    >>> grid = Bin1D("x", edges=[0, 1, 2]) @ Bin1D("y", edges=[0, 1, 2])
    >>> key = grid.queries.extrema("mass", mode="max").value
    >>> plan = grid[key]
    >>> assert grid.queries.describe(key)["available"] and callable(plan)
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
    example = ColumnGroup(
        axis="xy",
        factory=extrema,
        arguments='("rho", mode="max")',
        sample="sim.gas",
        inputs="gas density rho, temperature temp and integer particle IDs iord",
        notes="Per cell, compare finite scalar target values and select the first tied row in the input. "
        "Check valid before interpreting placeholders.",
    )

    @derived(name=f"extrema_{key}", version=1, raw=True, hidden=True)
    @example.document(key, _COLUMNS[key] if key in _COLUMNS else _EXTRAS[key])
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
    for key in (*_COLUMNS, *_EXTRAS):
        _column(key)
