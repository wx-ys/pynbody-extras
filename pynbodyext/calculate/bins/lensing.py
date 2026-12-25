"""Projected annular lensing with measured mass inside the first bin edge."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.util._particle_fields import gas_scalar
from pynbodyext.util.arrays import scalar_in_units as _scalar

from ._groups import register_columns, requests
from ._measurements._dynamics import _geometry, _total
from .arrays import BinsArray  # noqa: TC001 - public result annotations
from .extensions import BinQuery  # noqa: TC001 - public result annotations

if TYPE_CHECKING:
    from pynbody.snapshot import SimSnap

    from .result import BinNDResult

_SIGMA = "Msol kpc^-2"


def _critical(value: Any) -> float:
    if isinstance(value, str) and value == "foreground":
        return np.inf
    if np.asarray(value).shape == () and np.asarray(value).dtype.kind in "iuf" and np.isposinf(value):
        if units.has_unit(value):
            value.units.ratio(_SIGMA)
        return np.inf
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


def measure(bins: BinNDResult, params: Any, *, sim: SimSnap | None = None) -> dict[str, Any]:
    if sim is None:
        sim = bins.sim
    geometry = _geometry(sim, bins, "rxy")
    if not bins.axes[0].is_continuous:
        raise ValueError("Use contiguous projected annuli.")
    edges = np.r_[np.asarray(geometry["r_min"]), float(geometry["r_max"][-1])]
    mass = gas_scalar(sim, "mass", "Msol")
    group = bins.model.particle_bin
    if group is None:
        raise ValueError("Annular lensing requires particle membership.")
    inside = group >= 0
    # Compare at the same precision as bin assignment. A Python float cut
    # against float32 radii can otherwise round back onto the last core particle.
    core = mass[np.asarray(sim["rxy"], dtype=float) < float(bins.mins[0])].sum()
    annuli = _total(group[inside], mass[inside], bins.nbins)
    if not np.isfinite(annuli).all() or not np.isfinite(core):
        raise ValueError("Require finite annular and interior masses.")
    critical = np.inf if params.sigma_crit is None else _critical(params.sigma_crit)
    result = from_annuli(edges, annuli, float(core), critical, _sheet(params.background))
    if params.sigma_crit is None:
        del result["kappa"], result["tangential_shear"]
    return result


@dataclass(frozen=True, kw_only=True)
class _Options:
    sigma_crit: float | str | None = None
    background: float = 0.0


@dataclass(frozen=True)
class LensingQueries:
    """Finite-annulus densities, convergence and tangential shear at the outer edge."""

    annular_mass: BinQuery[BinsArray]
    enclosed_mass: BinQuery[BinsArray]
    sigma: BinQuery[BinsArray]
    mean_sigma: BinQuery[BinsArray]
    delta_sigma: BinQuery[BinsArray]
    kappa: BinQuery[BinsArray]
    tangential_shear: BinQuery[BinsArray]


_NAMES = {key: "lensing_" + key for key in LensingQueries.__annotations__}
_NAMES["delta_sigma"] = "delta_sigma"


def lensing(sigma_crit: float | str, *, background: float | str = 0.0) -> LensingQueries:
    """Compute lensing using physical surface density in Msol/kpc².

    A foreground source has zero lensing efficiency.
    """
    critical = _critical(sigma_crit)
    return requests(
        LensingQueries,
        _NAMES,
        _Options(sigma_crit="foreground" if np.isinf(critical) else critical, background=_sheet(background)),
    )


def register() -> None:
    register_columns(
        _NAMES,
        _Options,
        measure,
        version=1,
        ndim=1,
        axis=("rxy",),
        particles=("pos", "mass"),
        hidden=("kappa", "tangential_shear"),
    )
