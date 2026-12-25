"""Shared weak lensing calculations on annular mass data."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from pynbodyext.kernels.dynamics import _total
from pynbodyext.kernels.lensing import _critical, _sheet, from_annuli
from pynbodyext.util._particle_fields import gas_scalar

from ._radial import _geometry

if TYPE_CHECKING:
    from pynbody.snapshot import SimSnap

    from pynbodyext.calculate.bins._particle_inputs import ParticleInputs


def measure(bins: ParticleInputs, params: Any, *, sim: SimSnap | None = None) -> dict[str, Any]:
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
