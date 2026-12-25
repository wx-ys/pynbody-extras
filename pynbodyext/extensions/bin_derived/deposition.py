"""Versioned conservative scalar deposition on a Cartesian grid."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cache
from itertools import permutations
from typing import TYPE_CHECKING, Any

from pynbodyext.calculate.bins._column_docs import ColumnGroup, column_metadata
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

    values: _Column = field(
        metadata=column_metadata(
            "Deposit a particle field onto the grid as cell sums or weighted means.",
            "With no weight_field, output Σ K_i F_i in field units with K_i the fraction assigned to this "
            "cell. With weights w, divide Σ K_i w_i F_i by Σ K_i w_i.",
        )
    )
    cell_measure: _Column = field(
        metadata=column_metadata(
            "Return each deposition cell's physical measure for converting totals to densities.",
            "Multiply physical axis widths for each cell. In 2D with physical kpc edges this yields area in kpc².",
        )
    )
    _density: _Column | None = field(
        metadata=column_metadata(
            "Divide the deposited field sum by each cell's physical measure.",
            "Divide the deposited sum by physical cell measure. For projected mass this gives a surface "
            "density. Use an unweighted sum.",
            selector="density",
        )
    )
    _weight: _Column | None = field(
        metadata=column_metadata(
            "Accumulate the deposited weight that normalizes a weighted mean in each cell.",
            "Return Σ K_i w_i in weight units, the deposited denominator of Σ K_i w_i F_i / Σ K_i w_i. "
            "K_i is the fraction assigned to this cell.",
            selector="weight",
        )
    )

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

    Parameters
    ----------
    field : str, optional
        Scalar field to deposit, defaulting to mass.
    method : {"ngp", "cic", "sph"}, optional
        Assignment method. CIC is the default. SPH uses a two- or three-dimensional grid.
    weight_field : str, optional
        Set a weight field to request a weighted mean. The default yields sums.
    field_units : str, optional
        Convert the deposited field to these units before assignment.
    smooth_field : str, optional
        Smoothing length field for SPH, defaulting to smooth.
    periodic : bool, optional
        Wrap every particle centre into the domain. The default excludes centres outside the
        grid.

    Returns
    -------
    DepositQueries
        Cell values and cell_measure, with density for sums or weight for weighted means.

    See Also
    --------
    Bin1D : Define a bin axis before constructing a query.

    Notes
    -----
    NGP assigns each particle to a cell. CIC distributes to adjacent centres. Normalized SPH
    uses centres within twice the smoothing length and falls back to CIC for unresolved
    kernels. With assignment coefficients a, values are sum(a x) or sum(a w x)/sum(a w) when
    weight_field is set. Enable periodic wrapping only on a complete periodic domain. Use
    ParticleDeposit for vector and tensor fields.

    Examples
    --------
    Build a deferred field. Call plan(sim) after checking the selection, units and input fields.

    >>> from pynbodyext.calculate import Bin1D
    >>> grid = Bin1D("x", edges=[0, 1, 2]) @ Bin1D("y", edges=[0, 1, 2])
    >>> key = grid.queries.deposit("mass", method="cic").values
    >>> plan = grid[key]
    >>> assert grid.queries.describe(key)["available"] and callable(plan)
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


def _register(member: str) -> None:
    name = member.lstrip("_")
    example = (
        ColumnGroup(
            axis="xy",
            factory=deposit,
            arguments='("temp", weight_field="mass")',
            result=DepositQueries,
            sample="sim.gas",
            inputs="gas mass and temperature temp",
            notes="Set weight_field for a weighted mean. The example uses continuous Cartesian pixels with mass "
            "weighting.",
        )
        if name == "weight"
        else ColumnGroup(
            axis="xy",
            factory=deposit,
            arguments='("mass", method="cic")',
            result=DepositQueries,
            sample="sim.gas",
            inputs="gas masses",
            notes="On a continuous Cartesian grid CIC shares the field among adjacent centres. NGP uses cell "
            "membership. Nonperiodic deposition excludes particle centres outside the grid.",
        )
    )

    @derived(
        name="deposit_" + name,
        version=1,
        coordinates=_COORDINATES,
        condition=_continuous,
        particles=("pos",),
        raw=True,
        method_parameter="method",
    )
    @example.document(member)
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
    for member in DepositQueries.__annotations__:
        _register(member)
