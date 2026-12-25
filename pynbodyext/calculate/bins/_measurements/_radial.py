"""Particle field and radial membership checks shared by bin queries and scientific properties."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pynbody import units

from pynbodyext.calculate.bins._particle_inputs import ParticleMembership
from pynbodyext.calculate.bins.model import BinResultModel

if TYPE_CHECKING:
    import numpy as np
    from pynbody.snapshot import SimSnap

    from pynbodyext.calculate.bins.result import BinNDResult


def _radial_groups(sim: SimSnap, bins: BinNDResult) -> np.ndarray:
    """Return the existing radial assignment after checking its frame and units."""
    if (
        not isinstance(getattr(bins, "model", None), (BinResultModel, ParticleMembership))
        or bins.ndim != 1
        or bins.axes[0].prop not in ("r", "rxy")
    ):
        raise ValueError("bins must be a single radial axis over r or rxy.")
    groups = bins.model.particle_bin
    if bins.sim is not sim or groups is None:
        raise ValueError("bins must use the same particle view. Select the target with component.")
    # Explicit edges are interpreted numerically by the radial axis.
    # The original spec still carries any units the caller supplied.
    model = bins.model
    spec = model.axes_specs[0] if isinstance(model, ParticleMembership) else model.calculator.axes_specs[0]
    radial_units = getattr(bins.mins, "units", None)
    if radial_units is None:
        raise ValueError("Radial bins must have length units.")
    for name in ("edges", "lows", "highs"):
        bounds = getattr(spec, name)
        if units.has_units(bounds) and bounds.units != radial_units:
            raise ValueError(f"Explicit {name} must use the radial field's current units ({radial_units}).")
    return groups
