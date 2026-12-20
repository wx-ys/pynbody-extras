"""Single lens plane with physical surface densities in the selected frame."""

from collections.abc import Mapping
from typing import Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap

from pynbodyext.calculate import BinNDResult, Param, PostprocessorBase, PropertyBase
from pynbodyext.calculate.params.fields import record_init_value

from ._gas import gas_scalar
from .columns import _scalar
from .dynamics import _geometry, _same_frame, _total
from .observation import _background, _distance, _positive
from .population import _array, _axis

__all__ = ["LensingMap", "LensingProfile", "lensing_geometry", "lensing_map", "lensing_profile"]

_SIGMA = "Msol kpc^-2"
_PREFACTOR = units.c.in_units("km s^-1") ** 2 / (4 * np.pi * units.G.in_units("kpc km^2 s^-2 Msol^-1"))


def lensing_geometry(lens_redshift: float, source_redshift: float, *, cosmology: Any) -> dict[str, Any]:
    """Angular diameter distances and physical critical surface density.

    Use a flat matter plus cosmological constant model as in
    observation_geometry. For a foreground or coincident source the
    lensing efficiency is zero, sigma_crit infinite and the effective
    lens-to-source distance zero. The observer is at z=0.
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


def _critical(value: Any) -> float:
    if isinstance(value, str) and value == "foreground":
        return np.inf
    if np.asarray(value).shape == () and np.asarray(value).dtype.kind in "iuf" and np.isposinf(value):
        if units.has_unit(value):
            value.units.ratio(_SIGMA)
        return np.inf
    return _positive(value, _SIGMA, "sigma_crit")


def _sheet(value: Any) -> float:
    background = _scalar(value, _SIGMA, "background")
    if background < 0:
        raise ValueError("Use a nonnegative background surface density.")
    return background


def lensing_map(projection: Mapping[str, Any], sigma_crit: Any, *, background: Any = 0.0) -> dict[str, Any]:
    """Convergence of a 2-D ParticleDeposit total mass map.

    Select depth, center and orientation upstream. Physical surface density,
    sigma_crit and any uniform background are in Msol/kpc². Conversion
    from comoving positions is handled by ParticleDeposit. A background
    sheet is subtracted before computing kappa. Missing pixels remain NaN.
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

    Bare inputs use kpc, Msol and Msol/kpc² in physical coordinates.
    At each outer radius R, estimate DeltaSigma as the mean density
    enclosed by R minus the local annular mean. Tangential shear is
    DeltaSigma/sigma_crit. This finite-bin estimator uses the annulus
    for the local density. It is not the reduced shear.

    When the first edge is positive, provide the mass inside that edge
    or leave enclosed quantities undefined. Masses include any uniform
    background sheet, which is removed from both surface densities.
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


def _freeze(node: Any) -> None:
    # Infinity is a valid distance limit but cannot appear in JSON recipes.
    critical = _critical(node.sigma_crit)
    node.sigma_crit = "foreground" if np.isposinf(critical) else critical
    node.background = _sheet(node.background)
    for key in ("sigma_crit", "background"):
        record_init_value(node, key, getattr(node, key))


@PostprocessorBase.dataclass
class LensingMap(PostprocessorBase[dict[str, Any]]):
    """Apply lensing_map to a projected mass deposit."""

    signature_name = "pynbodyext.properties.LensingMap"
    sigma_crit: Any
    background: Any = 0.0

    def __post_init__(self) -> None:
        _freeze(self)

    def process(self, value: Mapping[str, Any]) -> dict[str, Any]:
        return lensing_map(value, self.sigma_crit, background=self.background)


@PropertyBase.dataclass
class LensingProfile(PropertyBase[dict[str, Any]]):
    """Compute lensing_profile on contiguous Bin1D annuli over rxy.

    The xy origin sets the lens center. Select the redshift plane,
    viewing direction and full line-of-sight depth on this node or its
    pipeline. Include all mass inside the innermost annulus in that view.
    The inner mass is measured even when the radial axis starts above zero.
    Use lensing_profile for annular data with unknown inner coverage.
    """

    signature_name = "pynbodyext.properties.LensingProfile"
    bins: Param[BinNDResult]
    sigma_crit: Any
    background: Any = Param.static(default=0.0, kw_only=True)

    def __post_init__(self) -> None:
        _same_frame(self.bins)
        _freeze(self)

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, Any]:
        bins = params.bins
        geometry = _geometry(sim, bins, "rxy")
        if not bins.axes[0].is_continuous:
            raise ValueError("Use contiguous projected annuli.")
        edges = np.r_[np.asarray(geometry["r_min"]), float(geometry["r_max"][-1])]
        mass = gas_scalar(sim, "mass", "Msol")
        group = bins.model.particle_bin
        inside = group >= 0
        core = mass[np.asarray(sim["rxy"]) < float(bins.mins[0])].sum()
        annuli = _total(group[inside], mass[inside], bins.nbins)
        return lensing_profile(edges, annuli, params.sigma_crit, inner_mass=core, background=params.background)
