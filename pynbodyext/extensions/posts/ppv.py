"""Value-only spectral reductions for detached PPV cubes."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from pynbody.array import SimArray

from pynbodyext.calculate.nodes.post import Post

__all__ = ["PPVSpectrum", "PositionVelocity", "position_velocity", "ppv_spectrum"]


def _collapse(result: Mapping[str, Any], mask: np.ndarray | None, axis: int | tuple[int, int]) -> SimArray:
    cube = result["cube"]
    if mask is None:
        return cube.sum(axis=axis)
    mask = np.asarray(mask)
    if mask.dtype.kind != "b" or mask.shape != cube.shape[:2]:
        raise ValueError("mask must be boolean and match the first two dimensions of the cube.")
    return SimArray(np.sum(np.asarray(cube), axis=axis, where=mask[..., None]), cube.units)


def ppv_spectrum(result: Mapping[str, Any], mask: np.ndarray | None = None) -> SimArray:
    """Sum per-channel weights in the whole image or in pixels where mask is True.

    Parameters
    ----------
    result : mapping
        PPVCube output with per-channel integrals.
    mask : array-like of bool, optional
        True for included pixels in (nx, ny) order.

    Returns
    -------
    SimArray
        One weight per velocity channel, in the cube weight units.

    See Also
    --------
    PPVSpectrum : Configure a reusable cube reduction.

    Notes
    -----
    Sum the selected channel integrals without dividing by channel width. The
    example uses one solar mass per particle.

    Examples
    --------
    Use gas at x = 0.5 and 1.5 kpc, y = 0.5 kpc, with opposite z velocities of -10
    and 10 km/s. The xy bin plan sky has edges [0, 1, 2] and [0, 1] kpc.

    >>> import numpy as np
    >>> from pynbodyext.properties import ppv_spectrum, PPVCube
    >>> cube = PPVCube(sky, [-20, 0, 20])(gas)
    >>> data = ppv_spectrum(cube)
    >>> np.testing.assert_allclose(data, [1, 1])
    """
    return _collapse(result, mask, (0, 1))


def position_velocity(result: Mapping[str, Any], axis: str | None = None, mask: np.ndarray | None = None) -> SimArray:
    """Keep the named spatial axis (default first) and velocity inside an optional slit mask.

    Parameters
    ----------
    result : mapping
        PPVCube output with per-channel integrals.
    axis : str, optional
        Spatial axis to retain, defaulting to the first.
    mask : array-like of bool, optional
        True for included pixels in (nx, ny) order.

    Returns
    -------
    SimArray
        Array of shape (n_position, n_velocity), in the cube weight units.

    See Also
    --------
    PositionVelocity : Configure a reusable cube reduction.

    Notes
    -----
    Sum the selected channel integrals without dividing by channel width. The
    example uses one solar mass per particle.

    Examples
    --------
    Use gas at x = 0.5 and 1.5 kpc, y = 0.5 kpc, with opposite z velocities of -10
    and 10 km/s. The xy bin plan sky has edges [0, 1, 2] and [0, 1] kpc.

    >>> import numpy as np
    >>> from pynbodyext.properties import position_velocity, PPVCube
    >>> cube = PPVCube(sky, [-20, 0, 20])(gas)
    >>> data = position_velocity(cube)
    >>> np.testing.assert_allclose(data, np.eye(2))
    """
    if axis is None:
        axis = result["x_axis"]
    if axis not in (result["x_axis"], result["y_axis"]):
        raise ValueError("axis must name a spatial coordinate in the projection.")
    return _collapse(result, mask, 1 if axis == result["x_axis"] else 0)


@dataclass(frozen=True)
class PPVSpectrum(Post[dict[str, Any], SimArray], name="ppv_spectrum"):
    """Sum PPV weights along both spatial axes.

    Parameters
    ----------
    mask : array-like of bool, optional
        True for included pixels in (nx, ny) order.

    Returns
    -------
    SimArray
        The process(cube) method returns one weight per velocity channel, in the
        cube weight units.

    See Also
    --------
    ppv_spectrum : Collapse an existing result directly.

    Notes
    -----
    Sum the selected channel integrals without dividing by channel width. The
    example uses one solar mass per particle.

    Examples
    --------
    Use gas at x = 0.5 and 1.5 kpc, y = 0.5 kpc, with opposite z velocities of -10
    and 10 km/s. The xy bin plan sky has edges [0, 1, 2] and [0, 1] kpc.

    >>> import numpy as np
    >>> from pynbodyext.properties import PPVSpectrum, PPVCube
    >>> cube = PPVCube(sky, [-20, 0, 20])(gas)
    >>> data = PPVSpectrum().process(cube)
    >>> np.testing.assert_allclose(data, [1, 1])
    """

    mask: np.ndarray | None = None

    def process(self, value: Mapping[str, Any]) -> SimArray:
        """Sum both spatial dimensions of the optionally masked cube to obtain one weight per channel."""
        return ppv_spectrum(value, self.mask)


@dataclass(frozen=True)
class PositionVelocity(Post[dict[str, Any], SimArray], name="position_velocity"):
    """Collapse a measured PPV cube along one spatial direction.

    Parameters
    ----------
    axis : str, optional
        Spatial axis to retain, defaulting to the first.
    mask : array-like of bool, optional
        True for included pixels in (nx, ny) order.

    Returns
    -------
    SimArray
        The process(cube) method returns an array of shape (n_position, n_velocity),
        in the cube weight units.

    See Also
    --------
    position_velocity : Collapse an existing result directly.

    Notes
    -----
    Sum the selected channel integrals without dividing by channel width. The
    example uses one solar mass per particle.

    Examples
    --------
    Use gas at x = 0.5 and 1.5 kpc, y = 0.5 kpc, with opposite z velocities of -10
    and 10 km/s. The xy bin plan sky has edges [0, 1, 2] and [0, 1] kpc.

    >>> import numpy as np
    >>> from pynbodyext.properties import PositionVelocity, PPVCube
    >>> cube = PPVCube(sky, [-20, 0, 20])(gas)
    >>> data = PositionVelocity().process(cube)
    >>> np.testing.assert_allclose(data, np.eye(2))
    """

    axis: str | None = None
    mask: np.ndarray | None = None

    def process(self, value: Mapping[str, Any]) -> SimArray:
        """Retain one sky axis and velocity by summing the cube over the other spatial axis."""
        return position_velocity(value, self.axis, self.mask)
