"""Pencil-beam transmission on a caller-supplied velocity sampling grid."""

from collections.abc import Mapping
from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from pynbody.array import SimArray
from scipy.ndimage import gaussian_filter1d
from scipy.special import voigt_profile

from pynbodyext.properties._catalogue import _array, _edges, _number
from pynbodyext.util._module_aliases import legacy_names as _legacy_names

__all__ = ["voigt_spectrum"]

_SPEED = "km s^-1"


def voigt_spectrum(
    sightline: Mapping[str, Any],
    velocity: ArrayLike,
    *,
    integrated_cross_section: Any,
    sigma: ArrayLike,
    lorentz_hwhm: Any = 0.0,
    instrumental_sigma: Any = 0.0,
) -> dict[str, SimArray]:
    """Synthesize one transition from the individual components of a Sightline.

    Parameters
    ----------
    sightline : mapping
        Matched particle_column (cm^-2) and velocity (km/s) vectors.
    velocity : array-like
        Increasing evaluation coordinates in km/s.
    integrated_cross_section : quantity
        Line strength integrated over velocity, in cm² km/s.
    sigma : array-like
        Positive Gaussian velocity width, scalar or per component.
    lorentz_hwhm : velocity, default 0
        Lorentz half-width at half maximum in km/s.
    instrumental_sigma : velocity, default 0
        Width of the Gaussian instrument response in km/s.

    Returns
    -------
    dict
        Point samples of dimensionless optical_depth, intrinsic_flux, flux and
        depth along the velocity axis.

    See Also
    --------
    Sightline : Measure particle columns on a directed gas segment.

    Notes
    -----
    Velocity samples, component velocities and all widths use km/s. Supply
    a positive Gaussian standard deviation per component or one common
    value. For pure thermal broadening sigma² = k_B T / m_ion. The Lorentz
    width is the half-width at half maximum in velocity space. Multiply
    each normalized Voigt profile by the component column (cm^-2) and
    line strength (cm² km/s), sum optical depths and exponentiate.

    Samples are point values. Resolve the narrowest features on this grid.
    An optional Gaussian line-spread function acts on the transmitted
    spectrum using a uniform grid, a kernel truncated at eight sigma and
    unit continuum outside the sampled range. Provide sufficient margins
    when measuring equivalent widths. The returned optical depth and
    intrinsic_flux precede the instrument. flux and depth follow it.

    Examples
    --------
    Check the central optical depth for a unit-width Gaussian of unit integrated
    strength.

    >>> import numpy as np
    >>> from pynbodyext.properties import voigt_spectrum
    >>> ray = {"velocity": [0.0], "particle_column": [1e14]}
    >>> data = voigt_spectrum(ray, [-1, 0, 1], integrated_cross_section=1e-14, sigma=1)
    >>> np.testing.assert_allclose(data["optical_depth"][1], 1 / np.sqrt(2 * np.pi))
    """
    grid = _edges(velocity, "velocity", _SPEED)
    centers = _array(sightline["velocity"], "component velocities", _SPEED)
    column = _array(sightline["particle_column"], "particle_column", "cm^-2")
    widths = _array(sigma, "sigma", _SPEED, vector=False)
    if not np.isfinite(widths).all() or np.any(widths <= 0):
        raise ValueError("Gaussian widths must be finite and positive.")
    if widths.ndim == 0:
        widths = np.broadcast_to(widths, centers.shape)
    if not len(grid) or column.shape != centers.shape or widths.shape != centers.shape:
        raise ValueError("Supply a nonempty velocity grid and aligned component arrays.")
    if not np.isfinite(centers).all() or not np.isfinite(column).all() or np.any(column < 0):
        raise ValueError("Component velocities and nonnegative columns must be finite.")
    strength = _number(integrated_cross_section, "cm^2 km s^-1", "integrated_cross_section")
    gamma = _number(lorentz_hwhm, _SPEED, "lorentz_hwhm")
    lsf = _number(instrumental_sigma, _SPEED, "instrumental_sigma")
    if strength <= 0 or gamma < 0 or lsf < 0:
        raise ValueError("Require positive cross section and nonnegative line widths.")
    tau = np.zeros_like(grid)
    # Bound temporary memory independently of the number of intersections.
    step = max(1, 262144 // len(grid))
    for start in range(0, len(column), step):
        rows = slice(start, start + step)
        phi = voigt_profile(grid[:, None] - centers[rows], widths[rows], gamma)
        tau += phi @ (strength * column[rows])
    if not np.isfinite(tau).all():
        raise ValueError("Nonfinite optical depth.")
    intrinsic = np.exp(-tau)
    # Keep both quantities independently accurate for weak and saturated lines.
    depth = -np.expm1(-tau)
    flux = intrinsic.copy()
    if lsf:
        steps = np.diff(grid)
        if not len(steps) or not np.allclose(steps, steps[0], rtol=1e-10, atol=0):
            raise ValueError("Instrumental broadening requires a uniform velocity grid.")
        pixels = lsf / steps[0]
        flux = gaussian_filter1d(intrinsic, pixels, mode="constant", cval=1.0, truncate=8)
        depth = gaussian_filter1d(depth, pixels, mode="constant", cval=0.0, truncate=8)
    return {
        "velocity": SimArray(grid.copy(), _SPEED),
        "optical_depth": SimArray(tau, "1"),
        "intrinsic_flux": SimArray(intrinsic, "1"),
        "flux": SimArray(flux, "1"),
        "depth": SimArray(depth, "1"),
    }


_legacy_names(__name__)
