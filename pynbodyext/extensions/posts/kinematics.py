"""Aperture diagnostics from detached line-of-sight velocity moments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.calculate.bins._adapters.kinematics import moment_queries
from pynbodyext.calculate.bins._projection import projection_geometry
from pynbodyext.calculate.bins.arrays import BinsArray
from pynbodyext.calculate.bins.extensions import BinQuery
from pynbodyext.calculate.bins.kinematics import KinematicsResult
from pynbodyext.calculate.nodes.post import Post
from pynbodyext.calculate.store.codec import BinValue
from pynbodyext.kernels import kinematics as kernel
from pynbodyext.util.arrays import _boundary_values, required_array

if TYPE_CHECKING:
    from pynbodyext.calculate.bins.archive import SavedBins

_Column = BinQuery[BinsArray]


def _radii(values: Any) -> tuple[float, ...]:
    values = _boundary_values(values, "apertures")
    if units.has_unit(values):
        values = values.in_units("kpc")
    if isinstance(values, (tuple, list)):
        values = [kernel._quantity(v, "kpc", "apertures") for v in values]
    elif isinstance(values, str) or units.is_unit(values):
        values = kernel._quantity(values, "kpc", "apertures")
    return tuple(map(float, kernel.aperture_radii(values)))


def _matrix(values: np.typing.ArrayLike, name: str) -> tuple[tuple[Any, ...], ...]:
    """Snapshot a kernel or label map in image order, including for recipe replay."""
    array = np.asarray(required_array(values, name))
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
    >>> stars["vel"] = SimArray([[0, 0, -2.0], [0, 0, 2.0]], "km s^-1")
    >>> stars["mass"] = SimArray([1.0, 1.0], "Msol")
    >>> plane = Bin1D("x", edges=[-1, 0, 1]) @ Bin1D("y", edges=[-1, 1])
    >>> op = KinematicsPost(bin_num=[[0, 0]], apertures=[1.0])
    >>> saved = plane(stars).select(*op.requires)
    >>> result = op.apply(saved)
    >>> assert np.allclose(result.velocity, 0.0) and np.allclose(result.dispersion, 2.0)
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
        speed = kernel._quantity(self.systemic_velocity, kernel._SPEED, "systemic_velocity")
        object.__setattr__(self, "systemic_velocity", speed)
        object.__setattr__(self, "apertures", _radii(self.apertures))
        for name in ("psf", "bin_num"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, _matrix(value, name))

    @property
    def requires(self) -> tuple[_Column, ...]:
        """List the count, tracer weight and velocity moment queries for this kinematic measurement."""
        return moment_queries(self.weight_field, self.band, self.systemic_velocity)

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
