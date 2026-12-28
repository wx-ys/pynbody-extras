"""Shared weak lensing calculations on annular mass data."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from pynbodyext.kernels.dynamics import _total
from pynbodyext.kernels.lensing import _critical, _sheet, from_annuli
from pynbodyext.util._particle_fields import gas_scalar

from ._radial import _geometry
from ._shared import grouped

if TYPE_CHECKING:
    from pynbody.snapshot import SimSnap

    from pynbodyext.calculate.bins._particle_inputs import ParticleInputs


def annular(bins: ParticleInputs, params: Any, *, sim: SimSnap | None = None) -> dict[str, Any]:
    """Share only the same critical density, background and requested lensing model."""
    critical = None if params.sigma_crit is None else _critical(params.sigma_crit)
    return grouped(bins.sim if sim is None else sim, bins, measure, critical, _sheet(params.background))


def measure(sim: SimSnap, bins: ParticleInputs, critical: float | None, background: float) -> dict[str, Any]:
    geometry = _geometry(sim, bins, "rxy")
    if not bins.axes[0].is_continuous:
        raise ValueError("Use contiguous projected annuli.")
    edges = np.r_[np.asarray(geometry["r_min"]), float(geometry["r_max"][-1])]
    mass = gas_scalar(sim, "mass", "Msol")
    group = bins.model.particle_bin
    assert group is not None
    inside = group >= 0
    # Compare at the same precision as bin assignment. A Python float cut
    # against float32 radii can otherwise round back onto the last core particle.
    core = mass[np.asarray(sim["rxy"], dtype=float) < float(bins.mins[0])].sum()
    annuli = _total(group[inside], mass[inside], bins.nbins)
    if not np.isfinite(annuli).all() or not np.isfinite(core):
        raise ValueError("Require finite annular and interior masses.")
    result = from_annuli(edges, annuli, float(core), np.inf if critical is None else critical, background)
    if critical is None:
        del result["kappa"], result["tangential_shear"]
    return result
