"""Replayable reductions of detached particle torque results."""

from typing import Any

from pynbodyext.analysis.torque import TorqueResult, _edges
from pynbodyext.calculate.nodes.base import CalculatorBase  # noqa: F401 - generated source annotation
from pynbodyext.calculate.nodes.postprocessors import PostprocessorBase
from pynbodyext.calculate.params.fields import Param, record_init_value
from pynbodyext.calculate.store.measurements import Measurement
from pynbodyext.util.camera import _unit_vector

__all__ = ["TorqueProfile", "TorqueMap"]


def _record_edges(node: Any, name: str, *, radial: bool = False) -> None:
    values = tuple(_edges(getattr(node, name), radial=radial).edges.tolist())
    setattr(node, name, values)
    record_init_value(node, name, values)


@PostprocessorBase.dataclass
class TorqueProfile(PostprocessorBase[Measurement]):
    """Reduce per-particle torques in cylindrical rings or spherical shells.

    Parameters
    ----------
    edges : array-like
        Increasing nonnegative edges in kpc, including the last upper boundary.
    geometry : {"cylindrical", "spherical"}, default "cylindrical"
        Use distance to the projection axis or distance to the origin.
    source : calculator
        Produces a TorqueResult.

    Returns
    -------
    Measurement
        calc(sim) and calc.run(sim).value give per-source vector torque
        (S, bins, 3), mass-weighted specific torque, projections, mass and counts.

    See Also
    --------
    TorqueResult.profile : Reduce a detached result.

    Notes
    -----
    The total in each bin sums target torques. Specific torque divides by
    target mass in the bin. A zero mass gives NaN.

    Examples
    --------
    With a small snapshot sim and the native solver installed,

    >>> from pynbodyext.properties import GravitationalTorque, TorqueProfile
    >>> profile = TorqueProfile([0, 1, 5], source=GravitationalTorque(softening=0.1))
    >>> assert profile(sim).mass.shape == (2,)
    """

    signature_name = "pynbodyext.properties.TorqueProfile"

    edges: Any
    geometry: str = Param.static(default="cylindrical", kw_only=True)

    def __post_init__(self) -> None:
        _record_edges(self, "edges", radial=True)
        if self.geometry not in ("spherical", "cylindrical"):
            raise ValueError("geometry must be cylindrical or spherical.")

    def process(self, value: Any) -> Measurement:
        """Reduce the upstream torque result without another gravity solve."""
        if not isinstance(value, TorqueResult):
            raise TypeError("TorqueProfile requires a TorqueResult.")
        return value.profile(self.edges, geometry=self.geometry)


@PostprocessorBase.dataclass
class TorqueMap(PostprocessorBase[Measurement]):
    """Sum signed torque maps along the source result's projection axis.

    Parameters
    ----------
    x_edges, y_edges : array-like
        Physical pixel edges in kpc. Include the last upper endpoint.
    north : array-like, optional
        Non-parallel vector projected onto the vertical axis. Default +y or
        +z near the y axis.
    source : calculator
        Produces a TorqueResult.

    Returns
    -------
    Measurement
        calc(sim) and calc.run(sim).value give vector torque (source, y, x, xyz),
        axial maps (source, y, x), specific values, pixel mass, counts and edges.

    See Also
    --------
    TorqueResult.map : Project an existing result.

    Notes
    -----
    Each particle contributes to one pixel or the excluded count. No smoothing
    or division by pixel area is applied. Specific torque divides by the mass
    in that pixel, yielding NaN when the mass is zero.

    Examples
    --------
    With a small snapshot sim and the native solver installed,

    >>> from pynbodyext.properties import GravitationalTorque, TorqueMap
    >>> image = TorqueMap([-2, 0, 2], [-1, 1], source=GravitationalTorque(softening=0.1))
    >>> assert image(sim).count.shape == (1, 2)
    """

    signature_name = "pynbodyext.properties.TorqueMap"

    x_edges: Any
    y_edges: Any
    north: Any = Param.static(default=None, kw_only=True)

    def __post_init__(self) -> None:
        _record_edges(self, "x_edges")
        _record_edges(self, "y_edges")
        if self.north is not None:
            self.north = tuple(_unit_vector(self.north).tolist())
            record_init_value(self, "north", self.north)

    def process(self, value: Any) -> Measurement:
        """Project the upstream result onto a right-handed sky plane."""
        if not isinstance(value, TorqueResult):
            raise TypeError("TorqueMap requires a TorqueResult.")
        return value.map(self.x_edges, self.y_edges, north=self.north)
