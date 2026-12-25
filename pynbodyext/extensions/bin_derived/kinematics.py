"""Versioned line-of-sight fields and aperture diagnostics on a detached grid."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from typing import TYPE_CHECKING, Any

from pynbodyext.calculate.bins._adapters.kinematics import COLUMNS as _COLUMNS, VERSION, Tracer as _Tracer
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

    count: _Column
    weight: _Column
    velocity: _Column
    dispersion: _Column
    v_rms: _Column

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

    Velocities are positive along the third axis. Bare systemic velocities use
    km/s. Use a nonnegative weight field or a stellar magnitude band.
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
    )
