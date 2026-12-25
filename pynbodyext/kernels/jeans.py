"""Local Jeans stability scales for physical densities and velocities."""

from typing import Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray

_G = units.G.in_units("kpc km^2 s^-2 Msol^-1")
_SPEED = "km s^-1"
_DENSITY = "Msol kpc^-3"


def _values(value: Any, target: str) -> np.ndarray:
    data = np.asarray(value)
    if np.ma.is_masked(value) or data.dtype.kind not in "iuf":
        raise ValueError(f"Supply real, unmasked values in {target}.")
    context = value.conversion_context() if hasattr(value, "conversion_context") else {}
    scale = value.units.ratio(target, **context) if units.has_unit(value) else 1.0
    values = data.astype(float, copy=False) * scale
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError(f"Supply finite, nonnegative values in {target}.")
    return values


def jeans_scales(density: Any, sound_speed: Any, *, dispersion: Any = None) -> dict[str, SimArray]:
    """Local Jeans length and mass in physical kpc and solar masses.

    Bare density and sound speed use Msol/kpc³ and km/s. Supply a 3-D RMS
    turbulent speed about the local mean to add isotropic support, with
    squared effective speed c_s² + dispersion² / 3. Density must be positive.
    The Jeans mass is the mass of a uniform sphere of diameter lambda_J.
    Inputs broadcast to a common shape.

    Parameters
    ----------
    density : array-like
        Positive finite gas density, bare values in Msol/kpc³.
    sound_speed : array-like
        Nonnegative finite thermal sound speed in km/s.
    dispersion : array-like, optional
        Nonnegative finite three-dimensional RMS random speed in km/s.

    Returns
    -------
    dict of SimArray
        Broadcast effective_sound_speed (km/s), jeans_length (kpc) and jeans_mass (Msol).

    See Also
    --------
    JeansAnalysis : Compare these scales with particle or cell resolution.

    Notes
    -----
    For uniform density rho, c_eff² = c_s² + dispersion²/3,
    lambda_J = c_eff sqrt(pi/(G rho)) and M_J = pi rho lambda_J³/6.
    The isotropic dispersion term assumes unresolved support. A coherent
    bulk flow should be removed before estimating dispersion.

    Examples
    --------
    >>> import numpy as np
    >>> from pynbodyext.properties import jeans_scales
    >>> j = jeans_scales([1e6, 4e6], 10)
    >>> np.testing.assert_allclose(j["jeans_mass"][0], 2 * j["jeans_mass"][1])
    """
    rho = _values(density, _DENSITY)
    if np.any(rho == 0):
        raise ValueError("Density must be positive.")
    speed = _values(sound_speed, _SPEED)
    if dispersion is not None:
        speed = np.hypot(speed, _values(dispersion, _SPEED) / np.sqrt(3.0))
    speed, rho = np.broadcast_arrays(speed, rho)
    length = speed * np.sqrt(np.pi / (_G * rho))
    return {
        "effective_sound_speed": SimArray(speed.copy(), _SPEED),
        "jeans_length": SimArray(length, "kpc"),
        "jeans_mass": SimArray(np.pi / 6 * rho * length**3, "Msol"),
    }
