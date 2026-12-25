"""Projected velocity moments in the active frame and their aperture statistics."""

from collections.abc import Mapping
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from pynbodyext.calculate.bins._measurements._kinematics import _angle as _angle, _weights as _weights, project
from pynbodyext.extensions.properties.kinematics import ProjectedKinematics
from pynbodyext.util._module_aliases import legacy_names as _legacy_names

__all__ = ["ProjectedKinematics", "combine_kinematics"]


def combine_kinematics(
    result: Mapping[str, Any], *, psf: ArrayLike | None = None, bin_num: ArrayLike | None = None
) -> dict[str, Any]:
    """Mix velocity moments from a live or detached ProjectedKinematics result.

    Parameters
    ----------
    result : mapping
        ProjectedKinematics moment maps in bin order.
    psf : array-like, optional
        Nonnegative point-spread kernel with odd dimensions, in image order.
    bin_num : array-like, optional
        Integer group IDs in image order. Use -1 to omit a pixel.

    Returns
    -------
    dict
        Pooled weights, mean velocity and dispersion in the input velocity units,
        and aperture statistics.

    See Also
    --------
    ProjectedKinematics : Accumulate the initial moments.

    Notes
    -----
    Both optional inputs use image order (ny, nx). Apply an odd, nonnegative
    PSF kernel to uniform pixels with zero padding, losing flux beyond the
    frame. Then pool moments within each integer group, e.g. AdaptiveMap.bin_num.
    Pixels labelled -1 are excluded. Each retained pixel keeps its local
    weight and receives the group velocity and dispersion. This preserves
    total weight when measuring the recomputed aperture profiles. The count
    map always describes the original particle assignment.

    Pool weighted first and second moments before computing the dispersion.
    Opposite velocities can yield a finite dispersion even if the original pixels
    are individually cold.

    Examples
    --------
    Use gas at x = 0.5 and 1.5 kpc, y = 0.5 kpc, with opposite z velocities of -10
    and 10 km/s. The xy bin plan sky has edges [0, 1, 2] and [0, 1] kpc.

    >>> import numpy as np
    >>> from pynbodyext.properties import combine_kinematics, ProjectedKinematics
    >>> raw = ProjectedKinematics(sky)(gas)
    >>> mixed = combine_kinematics(raw, bin_num=[[0, 0]])
    >>> np.testing.assert_allclose(mixed["velocity"], 0)
    """
    if psf is None and bin_num is None:
        raise ValueError("Supply a psf or bin_num.")
    radii = np.asarray(result["apertures"]["radius"].in_units("kpc"))
    return project(result, radii, result["axis_ratio"], result["pa_deg"], psf, bin_num)


_legacy_names(__name__)
