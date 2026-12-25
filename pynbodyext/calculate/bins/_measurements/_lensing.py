"""Shared weak lensing calculations on annular mass data."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.util._particle_fields import gas_scalar
from pynbodyext.util.arrays import scalar_in_units as _scalar

from ._dynamics import _geometry, _total

if TYPE_CHECKING:
    from pynbody.snapshot import SimSnap

    from pynbodyext.calculate.bins.result import BinNDResult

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
