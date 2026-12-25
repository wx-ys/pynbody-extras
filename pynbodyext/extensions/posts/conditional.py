"""Normalize the additive fields of a particle-free grid."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from pynbodyext.calculate.bins.conditional import conditional_distribution
from pynbodyext.calculate.nodes.post import Post

if TYPE_CHECKING:
    from pynbodyext.calculate.bins.archive import SavedBins


@dataclass(frozen=True)
class Conditional(Post["SavedBins", dict[str, Any]], name="conditional"):
    """Normalize additive columns along one axis of a detached grid.

    Parameters
    ----------
    axis : int or str
        Dimension index or bin alias to normalize.
    field : str, default "mass.sum"
        Nonnegative additive weights per cell.
    threshold : scalar, optional
        Physical bin boundary for the fraction at or above the threshold.
    per_dex : bool, default False
        Divide by log10 width instead of linear width. Requires positive edges.
    numerator : str, optional
        Aligned sum for cumulative means, zero wherever the weight is zero.

    Returns
    -------
    dict
        Applying to SavedBins gives fraction, density, total and inclusive
        cumulative fractions. A numerator adds forward_mean and reverse_mean.

    See Also
    --------
    conditional_distribution : Normalize an array with explicit edges.

    Notes
    -----
    At fixed other indices each fraction is w_i / sum(w). Density divides this
    fraction by the chosen bin width. Empty cells are identified by the required
    count column. A zero total gives undefined fractions. Means and other
    nonadditive fields cannot serve as weights.

    Examples
    --------
    Use a stellar snapshot sim at x = [0.25, 0.75, 1.5] kpc with y = z = 0.5 kpc
    and masses [1, 3, 5] Msol.

    >>> import numpy as np
    >>> from pynbodyext.calculate.bins.conditional import Conditional
    >>> from pynbodyext.calculate import Bin1D
    >>> x = Bin1D("x", edges=[0, 1, 2])
    >>> grid = x(sim)
    >>> saved = grid.select("mass.sum", "count")
    >>> out = Conditional("x").apply(saved)
    >>> np.testing.assert_allclose(out["fraction"], [4 / 9, 5 / 9])
    """

    axis: int | str
    field: str = "mass.sum"
    threshold: Any = None
    per_dex: bool = False
    numerator: str | None = None

    @property
    def requires(self) -> tuple[str, ...]:
        """List the field, counts and optional numerator needed for the conditional distribution."""
        columns = (self.field, "count") if self.numerator is None else (self.field, "count", self.numerator)
        return tuple(dict.fromkeys(columns))

    def process(self, value: SavedBins) -> dict[str, Any]:
        """Compute a conditional distribution along the selected axis from detached additive fields."""
        if not isinstance(getattr(value, "conversion_context", None), dict):
            raise TypeError("Use .conditional(...) or supply an offline grid with the declared additive columns.")
        return conditional_distribution(
            value[self.field],
            self.axis,
            threshold=self.threshold,
            per_dex=self.per_dex,
            numerator=value[self.numerator] if self.numerator is not None else None,
        )
