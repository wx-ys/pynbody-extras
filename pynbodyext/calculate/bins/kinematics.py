"""Result and grid adapters for projected kinematics."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import numpy as np  # noqa: TC002 - public result annotations
from pynbody.array import SimArray  # noqa: TC002 - public result annotations

from pynbodyext import _assembly
from pynbodyext.calculate.bins.images import ImageData, image_type, projection_image  # noqa: F401 - public hints
from pynbodyext.calculate.nodes.base import CalculatorBase
from pynbodyext.calculate.nodes.post import BoundPost  # noqa: TC001 - public shortcut annotation
from pynbodyext.calculate.store.measurements import Measurement

if TYPE_CHECKING:
    from pynbodyext.extensions.posts.kinematics import KinematicsPost as KinematicsPost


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

    def image(self, field: str = "velocity") -> ImageData:
        """Select a projected map in detector order, retaining its units and physical edges.

        Parameters
        ----------
        field : str, optional
            Choose velocity (default), dispersion, v_rms, weight, count or pixel_area.

        Returns
        -------
        ImageData
            Map in (ny, nx) order after any PSF convolution and spatial grouping.

        Examples
        --------
        Given a measured KinematicsResult named out, check the orientation.

        >>> import numpy as np
        >>> np.testing.assert_allclose(out.image().data, out.velocity.T)
        """
        return projection_image(self, field)


def _post_type() -> type[KinematicsPost]:
    return cast("type[KinematicsPost]", _assembly.resolve_post("value.projected_kinematics"))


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
    post = _post_type()
    operation = post(weight_field, band, systemic_velocity, apertures, axis_ratio, pa_deg, psf, bin_num)
    selected = grid.select(*operation.requires)
    if isinstance(selected, CalculatorBase):
        return operation(selected)
    return operation.apply(selected)
