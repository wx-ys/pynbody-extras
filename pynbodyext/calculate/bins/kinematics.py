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

from ._groups import register_columns, requests
from ._measurements import _kinematics as kernel
from ._projection import CARTESIAN_PLANES, cartesian, projection_geometry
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
        """List the columns needed by KinematicsPost.

        RMS is recomputed after mixing.
        """
        return self.count, self.weight, self.velocity, self.dispersion


class KinematicsResult(Measurement):
    """Detached projected velocity maps and joint aperture statistics in bin order.

    Attributes
    ----------
    x_axis : str
        Horizontal coordinate.
    y_axis : str
        Vertical coordinate.
    los_axis : str
        Remaining coordinate with positive recession velocity.
    x_edges : SimArray
        Horizontal bin boundaries in kpc.
    y_edges : SimArray
        Vertical bin boundaries in kpc.
    pixel_area : SimArray
        Pixel areas in kpc².
    count : ndarray
        Particle counts in (nx, ny) order.
    weight : SimArray
        Total particle weight per pixel.
    velocity : SimArray
        Weighted mean recession velocity in km/s.
    dispersion : SimArray
        Population velocity dispersion in km/s.
    v_rms : SimArray
        Root mean square velocity in km/s.
    weight_field : str or None
        Weight field when using explicit linear weights.
    band : str or None
        Stellar band for magnitude-based weights.
    systemic_velocity : SimArray
        Subtracted line-of-sight speed in km/s.
    axis_ratio : float
        Aperture minor-to-major axis ratio.
    pa_deg : float
        Aperture angle in degrees.
    apertures : dict
        Cumulative radius, rotation support and orientation measurements.

    See Also
    --------
    ProjectionImage : Orient a measured velocity map for image operations.

    Notes
    -----
    The second moment obeys v_rms² = velocity² + dispersion². Undefined moments
    have NaN values. Use a common centre, viewing direction and velocity frame
    before combining or comparing maps.

    Examples
    --------
    Use a stellar snapshot sim at x = [0.25, 0.75, 1.5] kpc with y = z = 0.5 kpc
    and masses [1, 3, 5] Msol. All particles move along +z at 1 km/s.

    >>> import numpy as np
    >>> from pynbodyext.calculate.bins.kinematics import KinematicsResult
    >>> from pynbodyext.calculate import Bin1D
    >>> x = Bin1D("x", edges=[0, 1, 2])
    >>> y = Bin1D("y", edges=[0, 1])
    >>> out = (x @ y).kinematics()(sim)
    >>> assert isinstance(out, KinematicsResult)
    >>> np.testing.assert_allclose(out.velocity, 1)
    >>> np.testing.assert_allclose(out.dispersion, 0)
    """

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

    Centre and orient the particles before creating a Cartesian plane.
    Use grid.select(*op.requires) to save the count, weight, line-of-sight
    velocity and dispersion needed by op.apply. Positive velocity points
    along the remaining Cartesian axis. A saved set fixes the tracer and
    systemic velocity while allowing different apertures and pixel mixing.

    Parameters
    ----------
    weight_field : str, optional
        Nonnegative particle weight field, default mass.
    band : str or None, optional
        Use stellar luminosity weights proportional to 10**(-0.4 * magnitude).
        Select only stars and leave weight_field at its default.
    systemic_velocity : float or str, optional
        Velocity subtracted from the line-of-sight component, in km/s for
        bare numbers. The default is zero.
    apertures : array-like, optional
        Positive semimajor radii in kpc or compatible lengths. By default
        use the aperture reaching the most distant pixel centre.
    axis_ratio : float, optional
        Minor-to-major axis ratio in (0, 1], default one.
    pa_deg : float, optional
        Major-axis angle in degrees from the first grid axis toward the second.
    psf : array-like, optional
        Nonnegative point-spread kernel with odd dimensions in image order.
    bin_num : array-like, optional
        Integer group labels in image order. A label of -1 excludes a pixel.

    Returns
    -------
    KinematicsResult
        Applying the operation to SavedBins returns velocity, dispersion and
        v_rms maps in km/s in bin order, original particle counts and aperture
        statistics. Undefined ratios and unconstrained angles are NaN.

    See Also
    --------
    pynbodyext.properties.ProjectedKinematics : Measure a live particle selection.
    pynbodyext.properties.combine_kinematics : Mix existing moment maps directly.

    Notes
    -----
    Mix the point-spread kernel before grouping. The combined variance is
    the weighted mean of the internal variances plus the weighted variance
    of pixel velocities. Apertures include positive-weight pixel centres
    inside or on the ellipse. For weight F, projected circular radius R,
    mean velocity V and dispersion σ, lambda_r is the sum of F R |V| divided
    by the sum of F R sqrt(V² + σ²). This estimate uses pixel centres without
    partial-pixel area corrections.

    Examples
    --------
    Combining two equally weighted cold streams produces finite dispersion.

    >>> import numpy as np
    >>> import pynbody
    >>> from pynbody.array import SimArray
    >>> from pynbodyext.calculate import Bin1D, KinematicsPost
    >>> stars = pynbody.new(star=2)
    >>> stars["pos"] = SimArray([[-0.5, 0, 0], [0.5, 0, 0]], "kpc")
    >>> stars["vel"] = SimArray([[0, 0, -2.], [0, 0, 2.]], "km s^-1")
    >>> stars["mass"] = SimArray([1., 1.], "Msol")
    >>> plane = Bin1D("x", edges=[-1, 0, 1]) @ Bin1D("y", edges=[-1, 1])
    >>> op = KinematicsPost(bin_num=[[0, 0]], apertures=[1.])
    >>> saved = plane(stars).select(*op.requires)
    >>> result = op.apply(saved)
    >>> assert np.allclose(result.velocity, 0.) and np.allclose(result.dispersion, 2.)
    >>> assert result.apertures["lambda_r"][0] == 0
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
        """List the count, tracer weight and velocity moment queries for this kinematic measurement."""
        return kinematics(
            weight_field=self.weight_field, band=self.band, systemic_velocity=self.systemic_velocity
        ).required

    def process(self, value: BinValue) -> KinematicsResult:
        """Measure aperture kinematics from detached count, weight, velocity and dispersion maps."""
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
