"""Value-only spectral reductions for detached PPV cubes."""

from collections.abc import Mapping
from typing import Any

import numpy as np
from pynbody.array import SimArray

from pynbodyext.util.arrays import array_unit_source, required_array


def _collapse(result: Mapping[str, Any], mask: np.ndarray | None, axis: int | tuple[int, int]) -> SimArray:
    data = result["cube"]
    cube = array_unit_source(data)
    if mask is not None:
        mask = np.asarray(required_array(mask, "Aperture mask"))
        if mask.dtype.kind != "b" or mask.shape != cube.shape[:2]:
            raise ValueError("mask must be boolean and match the first two dimensions of the cube.")
    if np.ma.is_masked(data):
        missing = np.ma.getmaskarray(data)
        if mask is None or np.any(missing, where=mask[..., None]):
            raise ValueError("Cannot integrate masked PPV channels in the selected pixels.")
    if mask is None:
        return cube.sum(axis=axis)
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
    Sum selected channel integrals without dividing by channel width.
    Missing channels outside the aperture are ignored. A missing selected
    channel or unknown mask entry prevents a complete spectrum.
    The example uses one solar mass per particle.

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
    Sum selected channel integrals without dividing by channel width.
    Require known mask membership and complete channel data in each
    selected pixel. Excluded pixels do not contribute to the diagram.
    The example uses one solar mass per particle.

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
