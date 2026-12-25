"""Single lens plane with physical surface densities in the selected frame."""

from collections.abc import Mapping
from typing import Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap

from pynbodyext.calculate import BinNDResult, Param, PostprocessorBase, PropertyBase
from pynbodyext.calculate.bins._measurements._lensing import _critical, _sheet, from_annuli, measure
from pynbodyext.calculate.params.fields import record_init_value
from pynbodyext.properties._catalogue import _array, _axis
from pynbodyext.properties.structure.dynamics import _same_frame
from pynbodyext.util.arrays import scalar_in_units as _scalar

from .observation import _background, _distance, _positive

__all__ = ["LensingMap", "LensingProfile", "lensing_geometry", "lensing_map", "lensing_profile"]

_SIGMA = "Msol kpc^-2"
_PREFACTOR = units.c.in_units("km s^-1") ** 2 / (4 * np.pi * units.G.in_units("kpc km^2 s^-2 Msol^-1"))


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
    sheet is subtracted before computing kappa. Missing pixels remain NaN.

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
    if "density" not in projection or not units.has_unit(projection["density"]):
        raise ValueError("Supply a total mass deposition with physical density units.")
    raw = _array(projection["density"], "density", _SIGMA, vector=False)
    if raw.ndim != 2 or np.isinf(raw).any() or np.any(raw < 0):
        raise ValueError("Use a nonnegative two-dimensional projected mass density.")
    critical = _critical(sigma_crit)
    sheet = _sheet(background)
    sigma = raw - sheet
    out = {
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
    radii, _ = _axis(edges, "kpc")
    mass = _array(annular_mass, "annular_mass", "Msol")
    if radii[0] < 0 or len(mass) != len(radii) - 1 or not np.isfinite(mass).all() or np.any(mass < 0):
        raise ValueError("Supply nonnegative radii and one finite nonnegative mass per annulus.")
    core = (0.0 if radii[0] == 0 else np.nan) if inner_mass is None else _scalar(inner_mass, "Msol", "inner_mass")
    if core < 0 or (radii[0] == 0 and core != 0):
        raise ValueError("inner_mass must be nonnegative and zero when the first edge is zero.")
    critical = _critical(sigma_crit)
    sheet = _sheet(background)
    return from_annuli(radii, mass, core, critical, sheet)


def _freeze(node: Any) -> None:
    # Infinity is a valid distance limit but cannot appear in JSON recipes.
    critical = _critical(node.sigma_crit)
    node.sigma_crit = "foreground" if np.isposinf(critical) else critical
    node.background = _sheet(node.background)
    for key in ("sigma_crit", "background"):
        record_init_value(node, key, getattr(node, key))


@PostprocessorBase.dataclass
class LensingMap(PostprocessorBase[dict[str, Any]]):
    """Apply lensing_map to a projected mass deposit.

    Parameters
    ----------
    sigma_crit : surface density
        Critical physical density in Msol/kpc². Positive infinity gives zero
        lensing.
    background : surface density, default 0
        Uniform sheet to subtract, in Msol/kpc².
    source : calculator
        ParticleDeposit of mass onto a physical two-dimensional grid.

    Returns
    -------
    dict
        .run(sim).value contains physical surface densities in Msol/kpc² and
        dimensionless convergence kappa in bin order.

    See Also
    --------
    lensing_geometry : Determine the critical density from redshifts.

    Notes
    -----
    Apply kappa = (surface density - background)/sigma_crit after projecting the
    chosen mass and depth. The example uses unit solar masses with one particle
    per square kpc.

    Examples
    --------
    Use gas at x = 0.5 and 1.5 kpc, y = 0.5 kpc, with opposite z velocities of -10
    and 10 km/s. The xy bin plan sky has edges [0, 1, 2] and [0, 1] kpc.

    >>> import numpy as np
    >>> from pynbodyext.properties import LensingMap, ParticleDeposit
    >>> node = LensingMap(10, source=ParticleDeposit(sky))
    >>> np.testing.assert_allclose(node(gas)["kappa"], 0.1)
    """

    signature_name = "pynbodyext.properties.LensingMap"
    sigma_crit: Any
    background: Any = 0.0

    def __post_init__(self) -> None:
        _freeze(self)

    def process(self, value: Mapping[str, Any]) -> dict[str, Any]:
        """Convert a projected mass deposit to convergence using the background and critical surface density."""
        return lensing_map(value, self.sigma_crit, background=self.background)


@PropertyBase.dataclass
class LensingProfile(PropertyBase[dict[str, Any]]):
    """Compute lensing_profile on contiguous Bin1D annuli over rxy.

    Parameters
    ----------
    bins : Bin1D
        Contiguous circular annuli in projected rxy with physical edges in kpc.
    sigma_crit : surface density
        Critical physical density in Msol/kpc². Positive infinity gives zero
        lensing.
    background : surface density, default 0
        Uniform sheet to subtract, in Msol/kpc².

    Returns
    -------
    dict
        .run(sim).value contains sigma and delta_sigma in Msol/kpc² plus
        dimensionless kappa and tangential_shear per annulus.

    See Also
    --------
    lensing_profile : Use previously accumulated annular masses.

    Notes
    -----
    The xy origin sets the lens center. Select the redshift plane,
    viewing direction and full line-of-sight depth on this node or its
    pipeline. Include all mass inside the innermost annulus in that view.
    The inner mass is measured even when the radial axis starts above zero.
    Use lensing_profile for annular data with unknown inner coverage.

    Divide annular mass by annular area and subtract the specified sheet before
    dividing by sigma_crit. Interpret tangential shear as a contrast with the
    enclosed mean.

    Examples
    --------
    Use two 1 Msol gas particles at (0.5, 0.5, 0.5) and (1.5, 0.5, 0.5) kpc.

    >>> import numpy as np
    >>> from pynbodyext.properties import LensingProfile
    >>> from pynbodyext.calculate import Bin1D
    >>> annuli = Bin1D("rxy", edges=[0, 1, 2])
    >>> out = LensingProfile(annuli, 10)(gas)
    >>> np.testing.assert_allclose(out["kappa"], 1 / (10 * np.pi * np.array([1, 3])))
    """

    signature_name = "pynbodyext.properties.LensingProfile"
    bins: Param[BinNDResult]
    sigma_crit: Any
    background: Any = Param.static(default=0.0, kw_only=True)

    def __post_init__(self) -> None:
        _same_frame(self.bins)
        _freeze(self)

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, Any]:
        """Measure annular surface density, excess density, convergence and tangential shear."""
        return measure(params.bins, params, sim=sim)
