"""Interpolate a single measured grid at requested points."""

from collections.abc import Mapping
from typing import Any

from pynbody.array import SimArray

from pynbodyext.calculate.nodes.base import CalculatorBase  # noqa: F401 - generated source annotation
from pynbodyext.calculate.nodes.postprocessors import PostprocessorBase
from pynbodyext.calculate.params.fields import Param  # noqa: F401 - generated source annotation
from pynbodyext.extensions._shared.parameters import _freeze_points
from pynbodyext.kernels.grids import sample_grid

__all__ = ["GridSample"]


@PostprocessorBase.dataclass
class GridSample(PostprocessorBase[SimArray]):
    """Interpolate a live or stored grid at physical sample coordinates.

    Parameters
    ----------
    points : array-like
        Sample coordinates in kpc with spatial dimensions last, in bin order.
    field : str, default "values"
        Name of a measured array on the input grid.
    method : {"cic", "ngp"}
        Interpolate linearly (default) or take the containing cell.
    source : calculator
        Upstream grid, map or spectral cube.

    Returns
    -------
    SimArray
        .run(sim).value has the point shape without the last coordinate axis,
        followed by any field components, in the input field units.

    See Also
    --------
    sample_grid : Interpolate an existing mapping.

    Notes
    -----
    The example deposits unit solar masses. Multilinear interpolation combines
    cell-centred values. Out-of-domain positions on a nonperiodic grid return NaN.

    Examples
    --------
    Use gas at x = 0.5 and 1.5 kpc, y = 0.5 kpc, with opposite z velocities of -10
    and 10 km/s. The xy bin plan sky has edges [0, 1, 2] and [0, 1] kpc.

    >>> import numpy as np
    >>> from pynbodyext.properties import GridSample, ParticleDeposit
    >>> plan = GridSample([[0.5, 0.5]], source=ParticleDeposit(sky))
    >>> np.testing.assert_allclose(plan(gas).in_units("Msol"), [1])
    """

    signature_name = "pynbodyext.properties.GridSample"
    points: Any
    field: str = "values"
    method: str = "cic"

    def __post_init__(self) -> None:
        _freeze_points(self)

    def process(self, value: Mapping[str, Any]) -> SimArray:
        """Interpolate the chosen grid field at the configured physical points in grid axis order."""
        return sample_grid(value, self.points, self.field, method=self.method)
