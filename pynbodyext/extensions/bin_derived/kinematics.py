"""Versioned line-of-sight fields and aperture diagnostics on a detached grid."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cache
from typing import TYPE_CHECKING, Any

from pynbodyext.calculate.bins._adapters.kinematics import COLUMNS as _COLUMNS, VERSION, Tracer as _Tracer
from pynbodyext.calculate.bins._column_docs import ColumnGroup, column_metadata
from pynbodyext.calculate.bins._groups import register_columns, requests
from pynbodyext.calculate.bins._measurements import _kinematics
from pynbodyext.calculate.bins._projection import CARTESIAN_PLANES, cartesian
from pynbodyext.calculate.bins.arrays import BinsArray
from pynbodyext.calculate.bins.extensions import BinQuery
from pynbodyext.calculate.bins.science import query_factory
from pynbodyext.kernels.kinematics import _SPEED, _quantity

if TYPE_CHECKING:
    from pynbodyext.calculate.bins._particle_inputs import ParticleInputs

_Column = BinQuery[BinsArray]


@dataclass(frozen=True)
class KinematicsQueries:
    """LOS moments of one tracer. The count includes zero-weight particles."""

    count: _Column = field(
        metadata=column_metadata(
            "Count tracers in each projected pixel, including those with zero weight.",
            "Count all assigned tracers in the pixel, including any with zero statistical weight.",
        )
    )
    weight: _Column = field(
        metadata=column_metadata(
            "Sum the tracer weights used for line-of-sight velocity moments in each pixel.",
            "The pixel weight Σ w normalizes the first and second velocity moments and retains the "
            "supplied weight units.",
        )
    )
    velocity: _Column = field(
        metadata=column_metadata(
            "Measure the weighted mean line-of-sight velocity relative to the specified systemic velocity.",
            "Mean recession velocity is V = Σ w v_los / Σ w in km/s.",
        )
    )
    dispersion: _Column = field(
        metadata=column_metadata(
            "Measure weighted line-of-sight velocity dispersion about the mean in each pixel.",
            "Use population dispersion sqrt(Σ w (v_los − V)² / Σ w) in km/s about pixel mean V.",
        )
    )
    v_rms: _Column = field(
        metadata=column_metadata(
            "Combine the mean line-of-sight velocity and its dispersion in quadrature.",
            "Use sqrt(V² + σ²) in km/s, including both pixel mean velocity V and population dispersion σ.",
        )
    )

    @property
    def required(self) -> tuple[_Column, ...]:
        """List the columns needed by KinematicsPost.

        RMS is recomputed after mixing.
        """
        return self.count, self.weight, self.velocity, self.dispersion


@query_factory
def kinematics(
    *, weight_field: str = "mass", band: str | None = None, systemic_velocity: float | str = 0.0
) -> KinematicsQueries:
    """Select projected weight and velocity moments on two Cartesian axes.

    Parameters
    ----------
    weight_field : str, optional
        Nonnegative tracer weight field, defaulting to mass.
    band : str, optional
        Use a stellar magnitude band for luminosity weighting. Leave weight_field at its
        default.
    systemic_velocity : float or str, optional
        Subtract this velocity before taking moments, in km/s for bare inputs. Defaults to zero.

    Returns
    -------
    KinematicsQueries
        Pixel count, weight, mean velocity, dispersion and RMS speed in native grid axis order.

    See Also
    --------
    Bin1D : Define a bin axis before constructing a query.

    Notes
    -----
    The omitted Cartesian axis sets the line of sight. For velocities v relative to the
    systemic velocity, V = sum(w v)/sum(w) and sigma² = sum(w (v - V)²)/sum(w). The RMS
    speed is sqrt(V² + sigma²). Choose the tracer weights and reference frame before
    interpreting the km/s maps. Velocities are positive along the omitted Cartesian axis.

    Examples
    --------
    Build a deferred field. Call plan(sim) after checking the selection, units and input fields.

    >>> from pynbodyext.calculate import Bin1D
    >>> grid = Bin1D("x", edges=[0, 1, 2]) @ Bin1D("y", edges=[0, 1, 2])
    >>> key = grid.queries.kinematics(weight_field="mass").dispersion
    >>> plan = grid[key]
    >>> assert grid.queries.describe(key)["available"] and callable(plan)
    """
    speed = _quantity(systemic_velocity, _SPEED, "systemic_velocity")
    tracer = _Tracer(weight_field=weight_field, band=band, systemic_velocity=speed)
    return requests(KinematicsQueries, _COLUMNS, tracer)


def _measure(grid: ParticleInputs, tracer: _Tracer) -> dict[str, Any]:
    return _kinematics.measure(grid.sim, grid, tracer.weight_field, tracer.band, tracer.systemic_velocity)


@cache
def register() -> None:
    register_columns(
        _COLUMNS,
        _Tracer,
        _measure,
        version=VERSION,
        ndim=2,
        condition=cartesian,
        coordinates=CARTESIAN_PLANES,
        particles=("pos", "vel"),
        docs=ColumnGroup(
            axis="xy",
            factory=kinematics,
            result=KinematicsQueries,
            sample="sim.star",
            inputs="stellar masses and rest-frame velocities",
            notes="Take the remaining Cartesian axis as the positive line of sight. Use w = mass by default and "
            "subtract systemic_velocity before forming moments. A zero total weight gives undefined "
            "velocity moments.",
        ),
    )
