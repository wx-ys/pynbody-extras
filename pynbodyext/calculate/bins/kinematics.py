"""Versioned line-of-sight fields and aperture diagnostics on a detached grid."""

from __future__ import annotations

from dataclasses import dataclass, fields
from functools import cache
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.calculate.nodes.base import CalculatorBase
from pynbodyext.calculate.nodes.post import BoundPost, Post
from pynbodyext.calculate.store.codec import BinValue
from pynbodyext.calculate.store.measurements import Measurement

from . import _kinematics as kernel
from ._gas_maps import CARTESIAN_PLANES, cartesian, projection_geometry
from ._groups import register_columns, requests
from .arrays import BinsArray
from .extensions import BinQuery

if TYPE_CHECKING:
    from .archive import SavedBins
    from .result import BinNDResult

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
        """Columns needed by KinematicsPost. RMS is recomputed after mixing."""
        return self.count, self.weight, self.velocity, self.dispersion


class KinematicsResult(Measurement):
    """Detached physical maps in grid order and joint aperture statistics."""

    x_axis: str
    y_axis: str
    los_axis: str
    x_edges: SimArray
    y_edges: SimArray
    pixel_area: SimArray
    count: np.ndarray
    weight: SimArray
    velocity: SimArray
    dispersion: SimArray
    v_rms: SimArray
    weight_field: str | None
    band: str | None
    systemic_velocity: SimArray
    axis_ratio: float
    pa_deg: float
    apertures: dict[str, np.ndarray]


_COLUMNS = {field.name: "los_" + field.name for field in fields(KinematicsQueries)}


@dataclass(frozen=True, kw_only=True)
class _Tracer:
    weight_field: str = "mass"
    band: str | None = None
    systemic_velocity: float = 0.0

    def __post_init__(self) -> None:
        kernel.validate_options(self.weight_field, self.band, 1.0, 0.0)
        kernel._finite_scalar(self.systemic_velocity, "systemic_velocity")


def _quantity(value: Any, unit: str, name: str) -> float:
    if isinstance(value, str) or units.is_unit(value):
        value = units.Unit(value).ratio(unit)
    elif units.has_unit(value):
        value = value.in_units(unit)
    return kernel._finite_scalar(value, name)


def kinematics(
    *, weight_field: str = "mass", band: str | None = None, systemic_velocity: float | str = 0.0
) -> KinematicsQueries:
    """Select projected weight and velocity moments on two Cartesian axes.

    Velocities are positive along the third axis. Bare systemic velocities use
    km/s. Use a nonnegative weight field or a stellar magnitude band.
    """
    speed = _quantity(systemic_velocity, kernel._SPEED, "systemic_velocity")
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


def _radii(values: Any) -> tuple[float, ...]:
    if units.has_unit(values):
        values = values.in_units("kpc")
    if isinstance(values, (tuple, list)):
        values = [_quantity(v, "kpc", "apertures") for v in values]
    elif isinstance(values, str) or units.is_unit(values):
        values = _quantity(values, "kpc", "apertures")
    return tuple(map(float, kernel.aperture_radii(values)))


def _matrix(values: np.typing.ArrayLike, name: str) -> tuple[tuple[Any, ...], ...]:
    """Snapshot a kernel or label map in image order, including for recipe replay."""
    array = np.asarray(values)
    if isinstance(values, BinsArray):
        array = values.grid.T
    if array.ndim != 2 or not array.size:
        raise ValueError(f"{name} requires a nonempty 2-D image.")
    if name == "bin_num":
        if array.dtype.kind not in "iu" or np.any(array < -1):
            raise ValueError("bin_num must be an integer image with -1 outside the partition.")
    elif array.dtype.kind not in "iuf" or not np.all(np.isfinite(array)):
        raise ValueError("psf requires finite real numbers.")
    return tuple(map(tuple, array.tolist()))


@dataclass(frozen=True)
class KinematicsPost(Post["SavedBins", KinematicsResult], name="projected_kinematics", version=1):
    """Merge detached velocity distributions and measure centred apertures.

    Supply an odd, nonnegative PSF in image order and/or integer group
    labels in image order. Labels of -1 exclude pixels. Mixing preserves
    the original count and accounts for both internal dispersion and the
    velocity differences between pixels. Bare aperture radii use kpc.
    """

    weight_field: str = "mass"
    band: str | None = None
    systemic_velocity: float | str = 0.0
    apertures: Any = ()
    axis_ratio: float = 1.0
    pa_deg: float = 0.0
    psf: np.typing.ArrayLike | None = None
    bin_num: np.typing.ArrayLike | None = None

    def __post_init__(self) -> None:
        kernel.validate_options(self.weight_field, self.band, self.axis_ratio, self.pa_deg)
        speed = _quantity(self.systemic_velocity, kernel._SPEED, "systemic_velocity")
        object.__setattr__(self, "systemic_velocity", speed)
        object.__setattr__(self, "apertures", _radii(self.apertures))
        for name in ("psf", "bin_num"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, _matrix(value, name))

    @property
    def requires(self) -> tuple[_Column, ...]:
        return kinematics(
            weight_field=self.weight_field, band=self.band, systemic_velocity=self.systemic_velocity
        ).required

    def process(self, value: BinValue) -> KinematicsResult:
        if not isinstance(value, BinValue) or not isinstance(getattr(value, "conversion_context", None), dict):
            raise TypeError("KinematicsPost consumes detached fields. Use grid.select(*op.requires).")
        grid = cast("SavedBins", value)
        data = projection_geometry(grid)
        count, weight, velocity, dispersion = (grid[q] for q in self.requires)
        data.update(
            count=np.array(count),
            weight=SimArray(np.array(weight), weight.units),
            weight_field=self.weight_field if self.band is None else None,
            band=self.band,
            systemic_velocity=SimArray(self.systemic_velocity, kernel._SPEED),
        )
        kernel._maps(data, np.asarray(velocity.in_units(kernel._SPEED)), np.asarray(dispersion.in_units(kernel._SPEED)))
        return KinematicsResult(
            kernel.project(data, np.asarray(self.apertures), self.axis_ratio, self.pa_deg, self.psf, self.bin_num)
        )


def projected_kinematics(
    grid: Any,
    *,
    weight_field: str = "mass",
    band: str | None = None,
    systemic_velocity: float | str = 0.0,
    apertures: Any = (),
    axis_ratio: float = 1.0,
    pa_deg: float = 0.0,
    psf: np.typing.ArrayLike | None = None,
    bin_num: np.typing.ArrayLike | None = None,
) -> KinematicsResult | BoundPost[KinematicsResult]:
    """Prepare only the required maps on the source grid and apply a value operation."""
    axes = grid._axes_for_concat() if hasattr(grid, "_axes_for_concat") else grid.axes
    props = tuple(axis.prop for axis in axes)
    if len(props) != 2 or not all(p in ("x", "y", "z") for p in props) or props[0] == props[1]:
        raise ValueError("Kinematics requires two distinct Cartesian axes.")
    operation = KinematicsPost(weight_field, band, systemic_velocity, apertures, axis_ratio, pa_deg, psf, bin_num)
    selected = grid.select(*operation.requires)
    if isinstance(selected, CalculatorBase):
        return operation(selected)
    return operation.apply(selected)
