"""Normalize additive fields on measured or detached grids."""

from collections.abc import Mapping
from typing import Any

import numpy as np

from pynbodyext.calculate.bins.conditional import conditional_distribution
from pynbodyext.calculate.nodes.base import CalculatorBase  # noqa: F401 - inherited source annotation
from pynbodyext.calculate.nodes.postprocessors import PostprocessorBase
from pynbodyext.calculate.params.fields import Param  # noqa: F401 - inherited source annotation

__all__ = ["ConditionalDistribution"]


@PostprocessorBase.dataclass
class ConditionalDistribution(PostprocessorBase[dict[str, Any]]):
    """Read an additive query from bins or a named field in a detached grid.

    Parameters
    ----------
    axis : int or str
        Axis along which to normalize.
    field : str, optional
        Additive reference totals.
    threshold : scalar, optional
        Cut at a bin boundary.
    per_dex : bool, optional
        Scale by logarithmic bin width.
    numerator : str, optional
        Additional additive field.
    source : calculator
        Input grid or bins.

    Returns
    -------
    dict
        Conditional fractions and requested statistics for each slice.

    See Also
    --------
    conditional_distribution : Normalize an existing array.

    Notes
    -----
    With a single additive field the fraction is bin total divided by the slice sum. Densities
    need conversion to totals first.

    Examples
    --------
    Use a gas snapshot named gas with two particles on the x axis at
    0 and 1 kpc. Their masses are 1 and 2 Msol, temperatures 10000 K,
    densities equal, x velocities +3 and -3 km/s and IDs consecutive.

    Here the snapshot x field is in pc.

    >>> from pynbodyext.calculate import Bin1D
    >>> import numpy as np
    >>> from pynbodyext.properties import ConditionalDistribution
    >>> bins = Bin1D("x", edges=[-500, 500, 1500])
    >>> data = ConditionalDistribution("x", source=bins)(gas)
    >>> assert np.allclose(data["fraction"], [1 / 3, 2 / 3])
    """

    signature_name = "pynbodyext.properties.ConditionalDistribution"
    axis: int | str
    field: str = "mass.sum"
    threshold: Any = None
    per_dex: bool = False
    numerator: str | None = None

    def process(self, value: Any) -> dict[str, Any]:
        """Build a conditional distribution along one axis from additive grid totals."""
        axis = self.axis
        edges = None
        if isinstance(value, Mapping):
            axes = tuple(value["axes"])
            shape = tuple(len(e) - 1 for e in value["edges"])
            for key in (self.field, self.numerator):
                if key is not None and (
                    np.shape(value[key]) != shape
                    or ("cell_measure" in value and (key == "density" or (key == "values" and "weight" in value)))
                ):
                    raise ValueError("Select scalar additive totals rather than densities or means.")
            if isinstance(axis, str):
                axis = axes.index(axis)
            if not -len(axes) <= axis < len(axes):
                raise ValueError("Choose an existing grid axis.")
            edges = value["edges"][axis]
        return conditional_distribution(
            value[self.field],
            axis,
            edges,
            threshold=self.threshold,
            per_dex=self.per_dex,
            numerator=None if self.numerator is None else value[self.numerator],
        )
