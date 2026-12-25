"""Arc-length integration of static vector fields in physical coordinates."""

from collections.abc import Mapping, Sequence
from typing import Any

from pynbodyext.calculate.nodes.base import CalculatorBase  # noqa: F401 - inherited source annotation
from pynbodyext.calculate.nodes.postprocessors import PostprocessorBase
from pynbodyext.calculate.params.fields import Param  # noqa: F401 - inherited source annotation
from pynbodyext.extensions._shared.parameters import _freeze_line
from pynbodyext.kernels.streamlines import streamline

__all__ = ["Streamline"]


@PostprocessorBase.dataclass
class Streamline(PostprocessorBase[dict[str, Any]]):
    """Apply streamline to a deposited vector field or aligned Pipeline.

    Parameters
    ----------
    seed : array-like
        Starting physical xyz position in kpc.
    step : length
        Positive arc step in kpc.
    length : length
        Maximum path length in kpc per direction.
    field : str, default "values"
        Grid vector key with physical xyz components last.
    fields : sequence of str, optional
        Additional scalar quantities sampled along the line.
    direction : {"forward", "backward", "both"}
        Integrate along the field, against it or in both directions (default).
    source : calculator
        Deposited vector grid or pipeline of aligned grids.

    Returns
    -------
    dict
        .run(sim).value contains positions and signed arc lengths in kpc, vector
        coverage, sampled fields and termination status for each branch.

    See Also
    --------
    streamline : Trace a line from a detached field.

    Notes
    -----
    Integrate along the unit vector in each requested direction with fourth-order
    Runge–Kutta steps. The line traces a static field, so arc length does not
    encode travel time. A zero vector or unsupported intermediate point ends the
    branch.

    Examples
    --------
    Use box_bins with xyz edges [0, 1, 2] kpc per axis. The snapshot layer has one
    particle at each cell centre, 3 Msol at x = 0.5 and 1 Msol at x = 1.5 kpc. All
    velocities are 10 km/s along +x.

    >>> import numpy as np
    >>> from pynbodyext.properties import Streamline, ParticleDeposit
    >>> speed = ParticleDeposit(box_bins, "vel", weight_field="mass")
    >>> trace = Streamline([1, 1, 1], 0.1, 0.25, source=speed)
    >>> np.testing.assert_allclose(trace(layer)["position"][[0, -1], 0], [0.75, 1.25])
    """

    signature_name = "pynbodyext.properties.Streamline"
    seed: Any
    step: Any
    length: Any
    field: str = "values"
    fields: Sequence[str] = ()
    direction: str = "both"

    def __post_init__(self) -> None:
        _freeze_line(self)

    def process(self, value: Mapping[str, Any]) -> dict[str, Any]:
        """Trace a streamline from the seed through a gridded vector field in the requested direction."""
        return streamline(
            value, self.seed, self.step, self.length, field=self.field, fields=self.fields, direction=self.direction
        )
