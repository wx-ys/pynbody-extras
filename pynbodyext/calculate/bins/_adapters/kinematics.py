"""Column identities shared by LOS measurements and detached map analysis."""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import TYPE_CHECKING

from pynbodyext.calculate.bins._measurements import _kinematics as kernel
from pynbodyext.calculate.bins.extensions import BinQuery, _overrides

if TYPE_CHECKING:
    from pynbodyext.calculate.bins.arrays import BinsArray

VERSION = 1
MOMENTS = ("count", "weight", "velocity", "dispersion")
COLUMNS = {name: "los_" + name for name in (*MOMENTS, "v_rms")}


@dataclass(frozen=True, kw_only=True)
class Tracer:
    """Canonical settings for one population and velocity frame."""

    weight_field: str = "mass"
    band: str | None = None
    systemic_velocity: float = 0.0

    def __post_init__(self) -> None:
        kernel.validate_options(self.weight_field, self.band, 1.0, 0.0)
        kernel._finite_scalar(self.systemic_velocity, "systemic_velocity")


def moment_queries(
    weight_field: str, band: str | None, systemic_velocity: float | str
) -> tuple[BinQuery[BinsArray], ...]:
    """Select recorded moments by version and settings without activating any live measurements."""
    speed = kernel._quantity(systemic_velocity, kernel._SPEED, "systemic_velocity")
    tracer = Tracer(weight_field=weight_field, band=band, systemic_velocity=speed)
    settings = _overrides(inspect.signature(Tracer), vars(tracer))
    return tuple(BinQuery(COLUMNS[name], VERSION, settings) for name in MOMENTS)
