"""Cartesian grid geometry shared by live and detached projections."""

from __future__ import annotations

from itertools import permutations
from typing import TYPE_CHECKING, Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray

from ._particle_inputs import ParticleMembership
from .model import BinResultModel

if TYPE_CHECKING:
    from pynbody.snapshot import SimSnap

    from .archive import SavedBins
    from .result import BinNDResult


CARTESIAN_PLANES = tuple(permutations(("x", "y", "z"), 2))


def cartesian(bins: Any) -> bool:
    """Match a plane by the two actual coordinates, regardless of display aliases."""
    axes = tuple(bins.axes)
    return (
        len(axes) == 2
        and all(isinstance(axis.prop, str) and axis.prop in ("x", "y", "z") and axis.is_continuous for axis in axes)
        and axes[0].prop != axes[1].prop
    )


def _edges_kpc(sim: SimSnap | None, bins: BinNDResult | SavedBins, index: int) -> np.ndarray:
    axis = bins.axes[index]
    if not axis.is_continuous:
        raise ValueError("Each projection axis must be continuous.")
    if sim is not None and not np.isfinite(np.asarray(sim[axis.prop])).all():
        raise ValueError(f"Positions along the {axis.prop} axis must be finite.")
    source_units = getattr(axis.mins, "units", None)
    if source_units is None or (axis.units is not None and units.Unit(axis.units) != source_units):
        raise ValueError("Projection axis units must match the position field.")
    model = getattr(bins, "model", None)
    if isinstance(model, BinResultModel):
        context = model.sim.conversion_context()
    else:
        context = getattr(bins, "conversion_context", {})
    return np.asarray(axis.edges, dtype=float) * source_units.ratio("kpc", **context)


def projection_geometry(bins: BinNDResult | SavedBins, *, sim: SimSnap | None = None) -> dict[str, Any]:
    """Reconstruct physical edges and areas on either a live or a saved Cartesian grid."""
    if bins.ndim != 2:
        raise ValueError("bins must define a two-dimensional grid.")
    x, y = (axis.prop for axis in bins.axes)
    axes = ("x", "y", "z")
    if x not in axes or y not in axes or x == y:
        raise ValueError("Projection bins must use two distinct Cartesian axes from x, y and z.")
    x_edges, y_edges = (_edges_kpc(sim, bins, index) for index in (0, 1))
    area = np.outer(np.diff(x_edges), np.diff(y_edges))
    if not np.isfinite(area).all() or np.any(area <= 0):
        raise ValueError("Projection bins must have finite, positive physical areas.")
    return {
        "x_axis": x,
        "y_axis": y,
        "los_axis": next(axis for axis in axes if axis not in (x, y)),
        "x_edges": SimArray(x_edges, "kpc"),
        "y_edges": SimArray(y_edges, "kpc"),
        "pixel_area": SimArray(area, "kpc^2"),
    }


def _grid(sim: SimSnap, bins: BinNDResult) -> tuple[dict[str, Any], np.ndarray]:
    if not isinstance(getattr(bins, "model", None), (BinResultModel, ParticleMembership)) or bins.ndim != 2:
        raise ValueError("bins must define a two-dimensional grid.")
    group = bins.model.particle_bin
    if bins.sim is not sim or group is None:
        raise ValueError("bins must use the same particle view. Filter the measurement or its Pipeline.")
    return projection_geometry(bins, sim=sim), group
