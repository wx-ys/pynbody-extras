"""Value-only spectral reductions for detached PPV cubes."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from pynbody.array import SimArray

from pynbodyext.calculate.nodes.post import Post
from pynbodyext.kernels.ppv import position_velocity, ppv_spectrum

__all__ = ["PPVSpectrum", "PositionVelocity"]


@dataclass(frozen=True)
class PPVSpectrum(Post[dict[str, Any], SimArray], name="ppv_spectrum", version=2):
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
    Sum selected channel integrals without dividing by channel width.
    Missing channels outside the aperture are ignored. A missing selected
    channel or unknown mask entry prevents a complete spectrum.
    The example uses one solar mass per particle.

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
class PositionVelocity(Post[dict[str, Any], SimArray], name="position_velocity", version=2):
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
    Sum selected channel integrals without dividing by channel width.
    Require known mask membership and complete channel data in each
    selected pixel. Excluded pixels do not contribute to the diagram.
    The example uses one solar mass per particle.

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
