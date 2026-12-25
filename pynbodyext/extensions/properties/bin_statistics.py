"""Common-member extrema and conditional statistics for additive binned data."""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from pynbody.snapshot import SimSnap

from pynbodyext.calculate.bins._particle_inputs import particle_inputs
from pynbodyext.calculate.bins.extrema import bin_indices
from pynbodyext.calculate.bins.result import BinNDResult
from pynbodyext.calculate.nodes.base import CalculatorBase
from pynbodyext.calculate.nodes.properties import PropertyBase
from pynbodyext.calculate.params.fields import Param, record_init_value
from pynbodyext.extensions._shared.contracts import is_measurement
from pynbodyext.kernels.clump_catalogue import _members
from pynbodyext.kernels.extrema import label_indices, samples
from pynbodyext.kernels.values import _array
from pynbodyext.util._particle_fields import particle_column

__all__ = ["ParticleExtrema", "sample_at_extrema"]


def _indices(values: np.ndarray, groups: Any, mode: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return group labels, winning member rows and tie counts in group shape."""
    n = len(values)
    if isinstance(groups, Mapping):
        labels = _array(groups["labels"])
        if labels.ndim != 2 or labels.shape[1] != n or labels.dtype.kind not in "iu":
            raise ValueError("Expected one clump label per particle and level.")
        keys = np.arange(1, len(groups["parent"]) + 1)
        index = np.full(len(keys), -1)
        ties = np.zeros(len(keys), dtype=np.intp)
        for group, rows in _members(groups, labels):
            finite = rows[np.isfinite(values[rows])]
            if len(finite):
                op = np.argmax if mode == "max" else np.argmin
                winner = finite[op(values[finite])]
                index[group] = winner
                ties[group] = np.count_nonzero(values[finite] == values[winner])
        return keys, index, ties

    if isinstance(groups, BinNDResult):
        return bin_indices(values, particle_inputs(groups), mode)
    return label_indices(values, groups, mode)


def sample_at_extrema(
    values: Any, groups: Any, fields: Mapping[str, Any] | None = None, *, ids: Any = None, mode: str = "max"
) -> dict[str, Any]:
    """Sample aligned arrays at a common maximum or minimum in each group.

    Parameters
    ----------
    values : array-like
        One ranking scalar per member.
    groups : array-like, BinNDResult or mapping
        Positive labels, live bins or ParticleClumps output aligned with values.
    fields : mapping, optional
        Additional row-aligned arrays sampled at each winning index.
    ids : array-like, optional
        Integer particle identifiers in the same order.
    mode : {'max', 'min'}
        Choose the largest finite target by default, or the smallest.

    Returns
    -------
    dict
        Group IDs, winning index, validity, tie_count, value and requested fields or IDs. Bin
        outputs follow grid order.

    See Also
    --------
    ParticleExtrema : Bind the same sampling rule to a calculator.

    Notes
    -----
    Compute the extremal index once per group. Looking up a second column at that index
    preserves co-location even when its own extremum is elsewhere.

    Use a live BinNDResult, a ParticleClumps result or one integer label per
    member (zero denotes background). Bin group_id is zero based in grid
    shape. Label groups keep sorted positive IDs. Every clump level is kept.
    Nonfinite targets do not compete. Among equal values the first member
    in input order wins, even if its companion fields are missing.

    Empty groups have index -1, valid=False, zero tie count, NaN floating
    samples and zero integer placeholders. Consult valid for genuine ID zero.
    No snapshot is required when supplying aligned arrays and raw labels.

    Examples
    --------
    >>> from pynbodyext.properties import sample_at_extrema
    >>> peaks = sample_at_extrema([5, 5, 2], [1, 1, 2], {"T": [10, 90, 20]})
    >>> assert list(peaks["tie_count"]) == [2, 1]
    >>> assert list(peaks["fields"]["T"]) == [10, 20]
    """
    data = _array(values)
    if data.ndim != 1 or mode not in ("max", "min"):
        raise ValueError("Supply a scalar target per member and mode 'max' or 'min'.")
    return samples(values, _indices(data, groups, mode), fields, ids)


@PropertyBase.dataclass
class ParticleExtrema(PropertyBase[dict[str, Any]]):
    """Save a common member's fields while the particle selection is available.

    Parameters
    ----------
    groups : calculator
        Unscoped bins or particle clumps.
    field : str
        Scalar ranking field.
    fields : sequence of str, optional
        Columns to take from the same selected particle.
    mode : {'max', 'min'}, optional
        Which extreme to select.
    id_field : str or None, optional
        Identifier column.

    Returns
    -------
    dict
        Calling the calculator gives member indices and associated values per group.

    See Also
    --------
    sample_at_extrema : Select co-located measurements from arrays.

    Notes
    -----
    Each group selects one argmax or argmin. Other fields need not attain extrema there.

    Pass a bin or ParticleClumps calculator, then a scalar field name. Apply
    filters and transforms to the whole measurement. Set id_field=None for
    data without particle IDs. Positions, velocities, densities and masses
    follow the physical unit conventions of ParticleDeposit.

    Examples
    --------
    Use a gas snapshot named gas with two particles on the x axis at
    0 and 1 kpc. Their masses are 1 and 2 Msol, temperatures 10000 K,
    densities equal, x velocities +3 and -3 km/s and IDs consecutive.

    Here the snapshot x field is in pc.

    >>> from pynbodyext.calculate import Bin1D
    >>> from pynbodyext.properties import ParticleExtrema
    >>> grid = Bin1D("x", edges=[-10, 1100])
    >>> assert ParticleExtrema(grid, "mass", fields=("pos",))(gas)["index"][0] == 1
    """

    signature_name = "pynbodyext.properties.ParticleExtrema"
    groups: Param[Any]
    field: str
    fields: Sequence[str] = ("pos",)
    mode: str = Param.static(default="max", kw_only=True)
    id_field: str | None = Param.static(default="iord", kw_only=True)

    def __post_init__(self) -> None:
        if (
            not isinstance(self.groups, CalculatorBase)
            or self.groups.scope.transforms
            or self.groups.scope.filter is not None
        ):
            raise ValueError("Apply scope to ParticleExtrema and supply a bin or ParticleClumps calculator.")
        if isinstance(self.fields, str) or self.mode not in ("min", "max"):
            raise ValueError("Provide a sequence of fields and mode 'min' or 'max'.")
        names = (self.field, *self.fields) if self.id_field is None else (self.field, self.id_field, *self.fields)
        if any(not isinstance(k, str) or not k.strip() for k in names) or len(set(self.fields)) != len(self.fields):
            raise ValueError("Use nonempty field names without duplicate companions.")
        self.fields = tuple(self.fields)
        record_init_value(self, "fields", self.fields)

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, Any]:
        """Sample all requested fields at the same extremal particle in each bin or clump."""
        if not isinstance(params.groups, BinNDResult) and not is_measurement(self.groups, "ParticleClumps"):
            raise ValueError("Supply bins or ParticleClumps.")
        with sim.lazy_derive_off:
            ids = sim[params.id_field] if params.id_field else None

        def read(name: str) -> Any:
            return ids if name == params.id_field else particle_column(sim, name)

        return sample_at_extrema(
            read(params.field), params.groups, {k: read(k) for k in params.fields}, ids=ids, mode=params.mode
        )
