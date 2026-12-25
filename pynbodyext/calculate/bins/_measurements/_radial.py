"""Particle field and radial membership checks shared by bin queries and scientific properties."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from pynbody import units

from pynbodyext.calculate.bins._particle_inputs import ParticleMembership
from pynbodyext.calculate.bins.model import BinResultModel
from pynbodyext.util._particle_fields import (
    _physical as _physical,
    _ratio as _ratio,
    _readonly_column as _readonly_column,
    _real_scalar as _real_scalar,
    gas_scalar as gas_scalar,
    scalar_weights as scalar_weights,
)

if TYPE_CHECKING:
    from pynbody.snapshot import SimSnap

    from pynbodyext.calculate.bins.result import BinNDResult


def shell_radii(sim: SimSnap) -> np.ndarray:
    """Use the exact r field that determines shell membership, in position units."""
    if not len(sim):
        return np.empty(0)
    pos = sim["pos"]
    radial = sim["r"]
    radius = gas_scalar(sim, radial, pos.units, role="Radial positions")
    # Recomputing a float32 norm in float64 can move a boundary particle
    # into a different shell. Use the norm only to reject unrelated r fields.
    precision = float(np.finfo(float).eps)
    for array in (pos, radial):
        if array.dtype.kind == "f":
            precision = max(precision, float(np.finfo(array.dtype).eps))
    expected = np.linalg.norm(np.asarray(pos, dtype=float), axis=1)
    if not np.allclose(radius, expected, rtol=4 * precision, atol=0):
        raise ValueError("Spherical shells require r to match the distance computed from particle positions.")
    return radius


def _enclosed(radius: np.ndarray, mass: np.ndarray, limits: np.ndarray) -> np.ndarray:
    """Mass strictly inside each radius, including matter below the first shell."""
    # Sort the small set of apertures instead of the particle catalogue.
    unique, index = np.unique(limits.ravel(), return_inverse=True)
    groups = np.searchsorted(unique, radius, side="right")
    cumulative = np.bincount(groups, weights=mass, minlength=unique.size).astype(float, copy=False).cumsum()
    return cumulative[index].reshape(limits.shape)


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
