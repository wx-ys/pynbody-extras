"""Versioned line-of-sight fields and aperture diagnostics on a detached grid."""

from __future__ import annotations

from dataclasses import dataclass, fields
from functools import cache
from typing import TYPE_CHECKING, Any

from pynbodyext.calculate.bins._groups import register_columns, requests
from pynbodyext.calculate.bins._measurements import _kinematics as kernel
from pynbodyext.calculate.bins._projection import CARTESIAN_PLANES, cartesian
from pynbodyext.calculate.bins.arrays import BinsArray
from pynbodyext.calculate.bins.extensions import BinQuery
from pynbodyext.calculate.bins.science import query_factory

if TYPE_CHECKING:
    from pynbodyext.calculate.bins.result import BinNDResult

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


_COLUMNS = {field.name: "los_" + field.name for field in fields(KinematicsQueries)}


@dataclass(frozen=True, kw_only=True)
class _Tracer:
    weight_field: str = "mass"
    band: str | None = None
    systemic_velocity: float = 0.0

    def __post_init__(self) -> None:
        kernel.validate_options(self.weight_field, self.band, 1.0, 0.0)
        kernel._finite_scalar(self.systemic_velocity, "systemic_velocity")


@query_factory
def kinematics(
    *, weight_field: str = "mass", band: str | None = None, systemic_velocity: float | str = 0.0
) -> KinematicsQueries:
    """Select projected weight and velocity moments on two Cartesian axes.

    Velocities are positive along the third axis. Bare systemic velocities use
    km/s. Use a nonnegative weight field or a stellar magnitude band.
    """
    speed = kernel._quantity(systemic_velocity, kernel._SPEED, "systemic_velocity")
    tracer = _Tracer(weight_field=weight_field, band=band, systemic_velocity=speed)
    return requests(KinematicsQueries, _COLUMNS, tracer)


def _measure(grid: BinNDResult, tracer: _Tracer) -> dict[str, Any]:
    return kernel.measure(grid.sim, grid, tracer.weight_field, tracer.band, tracer.systemic_velocity)


@cache
def register() -> None:
    register_columns(
        _COLUMNS,
        _Tracer,
        _measure,
        version=1,
        ndim=2,
        condition=cartesian,
        coordinates=CARTESIAN_PLANES,
        particles=("pos", "vel"),
    )
