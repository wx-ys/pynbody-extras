"""Lensing contrasts and background corrections on annular mass data."""

from collections.abc import Mapping
from copy import deepcopy
from typing import Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.kernels.catalogue import bin_bounds, column_values
from pynbodyext.util.arrays import array_unit_source, quantity_values, required_array, scalar_in_units as _scalar

__all__ = ["lensing_geometry", "lensing_map", "lensing_profile"]

_SIGMA = "Msol kpc^-2"
_PREFACTOR = units.c.in_units("km s^-1") ** 2 / (4 * np.pi * units.G.in_units("kpc km^2 s^-2 Msol^-1"))


def _critical(value: Any) -> float:
    if isinstance(value, str) and value == "foreground":
        return np.inf
    value = required_array(value, "sigma_crit")
    raw = np.asarray(value)
    if raw.shape == () and raw.dtype.kind == "f" and np.isposinf(raw):
        # Even a zero-efficiency source needs a valid surface-density scale.
        return float(quantity_values(value, _SIGMA)) if units.has_unit(value) else np.inf
    critical = _scalar(value, _SIGMA, "sigma_crit")
    if critical <= 0:
        raise ValueError("sigma_crit must be positive.")
    return critical


def _sheet(value: Any) -> float:
    background = _scalar(value, _SIGMA, "background")
    if background < 0:
        raise ValueError("Use a nonnegative background surface density.")
    return background


def from_annuli(radii: np.ndarray, mass: np.ndarray, core: float, critical: float, sheet: float) -> dict[str, Any]:
    enclosed = mass.cumsum() + core
    lo, hi = radii[:-1], radii[1:]
    annulus = mass / (np.pi * (hi - lo) * (hi + lo))
    mean = enclosed / (np.pi * hi**2)
    delta = mean - annulus
    return {
        "r_min": SimArray(lo.copy(), "kpc"),
        "r_max": SimArray(hi.copy(), "kpc"),
        "radius": SimArray(hi.copy(), "kpc"),
        "annular_mass": SimArray(mass.copy(), "Msol"),
        "enclosed_mass": SimArray(enclosed, "Msol"),
        "inner_mass": SimArray(core, "Msol"),
        "inner_known": bool(np.isfinite(core)),
        "sigma_crit": SimArray(critical, _SIGMA),
        "background": SimArray(sheet, _SIGMA),
        "sigma": SimArray(annulus - sheet, _SIGMA),
        "mean_sigma": SimArray(mean - sheet, _SIGMA),
        "delta_sigma": SimArray(delta, _SIGMA),
        "kappa": SimArray((annulus - sheet) / critical, "1"),
        "tangential_shear": SimArray(delta / critical, "1"),
    }


def lensing_geometry(lens_redshift: float, source_redshift: float, *, cosmology: Any) -> dict[str, Any]:
    """Angular diameter distances and physical critical surface density.

    Parameters
    ----------
    lens_redshift : float
        Redshift of the deflector.
    source_redshift : float
        Redshift of the source.
    cosmology : mapping or SimSnap
        Flat background with h, omegaM0 and omegaL0.

    Returns
    -------
    dict
        Angular diameter distances in Mpc and sigma_crit in Msol/kpc².

    See Also
    --------
    lensing_profile : Apply the critical density to an annular mass distribution.

    Notes
    -----
    Use a flat matter plus cosmological constant model as in
    observation_geometry. For a foreground or coincident source the
    lensing efficiency is zero, sigma_crit infinite and the effective
    lens-to-source distance zero. The observer is at z=0.

    For a background source, sigma_crit = c² D_s / (4 pi G D_l D_ls) using angular
    diameter distances.

    Examples
    --------
    A foreground source experiences no lensing by the more distant plane.

    >>> import numpy as np
    >>> from pynbodyext.properties import lensing_geometry
    >>> model = dict(h=0.7, omegaM0=0.3, omegaL0=0.7)
    >>> geo = lensing_geometry(0.4, 0.2, cosmology=model)
    >>> assert np.isinf(geo["sigma_crit"])
    """
    from pynbodyext.kernels.observation import _distance, _positive
    from pynbodyext.util._cosmology import _background

    zl = _positive(lens_redshift, "1", "lens_redshift")
    zs = _scalar(source_redshift, "1", "source_redshift")
    if zs < 0:
        raise ValueError("source_redshift must be nonnegative.")
    bg = _background(cosmology)
    dl = _distance(0, zl, bg) / (1 + zl)
    ds = _distance(0, zs, bg) / (1 + zs)
    dls = _distance(zl, zs, bg) / (1 + zs) if zs > zl else 0.0
    efficiency = dls / ds if dls > 0 else 0.0
    critical = _PREFACTOR / (dl * 1000 * efficiency) if efficiency else np.inf
    return {
        "lens_redshift": zl,
        "source_redshift": zs,
        "behind_lens": zs > zl,
        "lens_distance": SimArray(dl, "Mpc"),
        "source_distance": SimArray(ds, "Mpc"),
        "lens_source_distance": SimArray(dls, "Mpc"),
        "efficiency": efficiency,
        "sigma_crit": SimArray(critical, _SIGMA),
    }


def lensing_map(projection: Mapping[str, Any], sigma_crit: Any, *, background: Any = 0.0) -> dict[str, Any]:
    """Convergence of a 2-D ParticleDeposit total mass map.

    Parameters
    ----------
    projection : mapping
        Two-dimensional total mass deposit with a unit-bearing density.
    sigma_crit : surface density
        Critical physical density in Msol/kpc². Positive infinity gives zero
        lensing.
    background : surface density, default 0
        Uniform sheet to subtract, in Msol/kpc².

    Returns
    -------
    dict
        Physical surface densities in Msol/kpc² and dimensionless convergence
        kappa in bin order.

    See Also
    --------
    LensingMap : Attach convergence to a projected mass measurement.

    Notes
    -----
    Select depth, center and orientation upstream. Physical surface density,
    sigma_crit and any uniform background are in Msol/kpc². Conversion
    from comoving positions is handled by ParticleDeposit. A background
    sheet is subtracted before computing kappa. Missing pixels remain NaN
    even for foreground sources. The returned area and pixel edges are
    independent of the input. Infinity still requires surface-density units
    when an explicit unit is supplied.

    Apply kappa = (surface density - background)/sigma_crit after projecting the
    chosen mass and depth. The example uses unit solar masses with one particle
    per square kpc.

    Examples
    --------
    Use gas at x = 0.5 and 1.5 kpc, y = 0.5 kpc, with opposite z velocities of -10
    and 10 km/s. The xy bin plan sky has edges [0, 1, 2] and [0, 1] kpc.

    >>> import numpy as np
    >>> from pynbodyext.properties import lensing_map, ParticleDeposit
    >>> mass = ParticleDeposit(sky)(gas)
    >>> out = lensing_map(mass, 10)
    >>> np.testing.assert_allclose(out["kappa"], 0.1)
    """
    if "density" not in projection or not units.has_unit(array_unit_source(projection["density"])):
        raise ValueError("Supply a total mass deposition with physical density units.")
    raw = column_values(projection["density"], "density", _SIGMA, vector=False)
    if raw.ndim != 2 or np.isinf(raw).any() or np.any(raw < 0):
        raise ValueError("Use a nonnegative two-dimensional projected mass density.")
    critical = _critical(sigma_crit)
    sheet = _sheet(background)
    sigma = raw - sheet
    geometry = {
        key: projection[key]
        for key in (
            "axes",
            "edges",
            "x_edges",
            "y_edges",
            "x_axis",
            "y_axis",
            "cell_measure",
            "periodic",
            "include_rightmost",
        )
        if key in projection
    }
    # One copy keeps aliases such as edges[0] and x_edges consistent.
    out = deepcopy(geometry)
    out.update(
        sigma_crit=SimArray(critical, _SIGMA),
        background=SimArray(sheet, _SIGMA),
        sigma=SimArray(sigma, _SIGMA),
        kappa=SimArray(sigma / critical, "1"),
    )
    return out


def lensing_profile(
    edges: Any, annular_mass: Any, sigma_crit: Any, *, inner_mass: Any = None, background: Any = 0.0
) -> dict[str, Any]:
    """Annular lensing estimates from projected masses and contiguous edges.

    Parameters
    ----------
    edges : array-like
        Increasing nonnegative annular edges, bare in kpc.
    annular_mass : array-like
        One total mass per annulus, bare in Msol.
    sigma_crit : surface density
        Critical physical density in Msol/kpc². Positive infinity gives zero
        lensing.
    inner_mass : mass, optional
        Mass within the first edge, bare in Msol.
    background : surface density, default 0
        Uniform sheet to subtract, in Msol/kpc².

    Returns
    -------
    dict
        Per-annulus sigma and delta_sigma in Msol/kpc², dimensionless kappa and
        tangential_shear.

    See Also
    --------
    LensingProfile : Measure annular masses from selected particles.

    Notes
    -----
    Bare inputs use kpc, Msol and Msol/kpc² in physical coordinates.
    At each outer radius R, estimate DeltaSigma as the mean density
    enclosed by R minus the local annular mean. Tangential shear is
    DeltaSigma/sigma_crit. This finite-bin estimator uses the annulus
    for the local density. It is not the reduced shear.

    When the first edge is positive, provide the mass inside that edge
    or leave enclosed quantities undefined. Masses include any uniform
    background sheet, which is removed from both surface densities.
    A missing critical density is invalid. A foreground source can use
    positive infinity with compatible surface-density units.

    Examples
    --------
    A uniform sheet has nonzero convergence and zero shear.

    >>> import numpy as np
    >>> from pynbodyext.properties import lensing_profile
    >>> r = np.array([0, 1, 2])
    >>> data = lensing_profile(r, 2 * np.pi * np.diff(r**2), 10)
    >>> np.testing.assert_allclose(data["kappa"], 0.2)
    >>> np.testing.assert_allclose(data["tangential_shear"], 0, atol=1e-14)
    """
    radii = bin_bounds(edges, "kpc")
    mass = column_values(annular_mass, "annular_mass", "Msol")
    if radii[0] < 0 or len(mass) != len(radii) - 1 or not np.isfinite(mass).all() or np.any(mass < 0):
        raise ValueError("Supply nonnegative radii and one finite nonnegative mass per annulus.")
    core = (0.0 if radii[0] == 0 else np.nan) if inner_mass is None else _scalar(inner_mass, "Msol", "inner_mass")
    if core < 0 or (radii[0] == 0 and core != 0):
        raise ValueError("inner_mass must be nonnegative and zero when the first edge is zero.")
    critical = _critical(sigma_crit)
    sheet = _sheet(background)
    return from_annuli(radii, mass, core, critical, sheet)
