"""Particle field and radial membership checks shared by bin queries and scientific properties."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.kernels.radial import validate_annuli

if TYPE_CHECKING:
    from pynbody.snapshot import SimSnap

    from pynbodyext.calculate.bins._particle_inputs import ParticleInputs


def _radial_groups(sim: SimSnap, bins: ParticleInputs) -> np.ndarray:
    """Return the existing radial assignment after checking its frame and units."""
    if bins.ndim != 1 or bins.axes[0].prop not in ("r", "rxy"):
        raise ValueError("bins must be a single radial axis over r or rxy.")
    groups = bins.model.particle_bin
    if bins.sim is not sim or groups is None:
        raise ValueError("bins must use the same particle view. Select the target with component.")
    # The materializer already checks explicit edges, lows and highs after
    # resolving dynamic values. Measurements consume only those physical bounds.
    if getattr(bins.mins, "units", None) is None:
        raise ValueError("Radial bins must have length units.")
    return groups


def _geometry(sim: SimSnap, bins: ParticleInputs, prop: str | None = None) -> dict[str, Any]:
    """Use one radial membership and physical axis, even for comoving coordinates."""
    _radial_groups(sim, bins)
    axis = bins.axes[0]
    if prop is not None and axis.prop != prop:
        raise ValueError(f"Use a Bin1D axis over {prop}.")
    length = getattr(bins.mins, "units", None)
    if length is None or (axis.units is not None and units.Unit(axis.units) != length):
        raise ValueError("Bin units must match the radial field.")
    if not np.isfinite(np.asarray(sim[axis.prop])).all():
        raise ValueError("Radii must be finite.")
    scale = length.ratio("kpc", **sim.conversion_context())
    lo, hi = (np.asarray(x, dtype=float) * scale for x in (bins.mins, bins.maxs))
    validate_annuli(lo, hi)
    radius = np.asarray(bins.centers, dtype=float) * scale
    return {"r_min": SimArray(lo, "kpc"), "r_max": SimArray(hi, "kpc"), "radius": SimArray(radius, "kpc")}
