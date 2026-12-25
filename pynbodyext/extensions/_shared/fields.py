"""Conservative particle deposition and sampling on Cartesian grids and at arbitrary positions."""

from collections.abc import Mapping
from typing import Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap

from pynbodyext.calculate.bins._measurements._deposition import (
    _BATCH,
    _accumulate as _accumulate,
    _kernel_pairs as _sph_pairs,
    _mean as _mean,
    _Pairs,
    _physical_unit as _physical_unit,
    _read as _read,
    _scale as _scale,
    _stencil as _stencil,
)
from pynbodyext.calculate.bins._values import _unit_text
from pynbodyext.calculate.params.fields import record_init_value
from pynbodyext.extensions._shared.neighbourhood import coordinates
from pynbodyext.util._particle_fields import gas_scalar, gas_volume
from pynbodyext.util.arrays import lengths_in_kpc as _lengths


def _kernel_pairs(pos: np.ndarray, h: np.ndarray, targets: np.ndarray, box: Any) -> _Pairs:
    """Share one stream of neighbours across fields using this sampler's batch size."""
    return _sph_pairs(pos, h, targets, box, batch=_BATCH)


def _points(points: Any, dim: int) -> np.ndarray:
    xyz = _lengths(points)
    if xyz.shape[-1:] != (dim,):
        raise ValueError(f"points must have a last dimension of length {dim}.")
    return xyz


def _freeze_points(node: Any, *, preserve_units: bool = False) -> None:
    # Preserve actual coordinates in long, portable recipes.
    if not isinstance(node.points, np.ndarray):
        return
    if preserve_units and isinstance(node.points, SimArray) and units.has_unit(node.points):
        if node.point_units is not None:
            raise ValueError("Use point_units only for bare coordinates.")
        # Resolve cosmological factors only when the snapshot is known.
        node.point_units = _unit_text(node.points.units)
        node.points = np.asarray(node.points)
        record_init_value(node, "point_units", node.point_units)
    if node.points.size:
        node.points = _lengths(node.points).tolist()
    record_init_value(node, "points", node.points)


def sample_grid(result: Mapping[str, Any], points: Any, field: str = "values", *, method: str = "cic") -> SimArray:
    """Sample a deposited field, projected map or stack of spectral channels.

    Parameters
    ----------
    result : mapping
        Deposited values and bin edges, with optional periodicity.
    points : array-like
        Sample coordinates in kpc with spatial dimensions last, in bin order.
    field : str, default "values"
        Name of a measured array on the input grid.
    method : {"cic", "ngp"}
        Interpolate linearly (default) or take the containing cell.

    Returns
    -------
    SimArray
        Field samples in original units, preserving vector or channel dimensions.

    See Also
    --------
    GridSample : Attach interpolation to a measurement graph.

    Notes
    -----
    Points have shape (..., ndim) in bin order in kpc or convertible units.
    Trailing field dimensions survive sampling. Use method='ngp' for cell
    ownership or 'cic' for multilinear interpolation. Positions outside a
    nonperiodic grid and positive-weight contributions from missing cells
    return NaN. A grid's periodic flag wraps coordinates before sampling.

    Examples
    --------
    Use a uniform 2 x 2 x 2 xyz grid with unit-kpc cells spanning [0, 2] per axis.
    The values field is 1 K everywhere.

    >>> import numpy as np
    >>> from pynbodyext.properties import sample_grid
    >>> out = sample_grid(grid, [[1, 1, 1]])
    >>> np.testing.assert_allclose(out.in_units("K"), [1])
    """
    bounds = result.get("edges", tuple(result[k] for k in ("x_edges", "y_edges", "z_edges") if k in result))
    include = result.get("include_rightmost", (True,) * len(bounds))
    axes = result.get("axes", ())
    # Stored PPV data carry the channel axis alongside both spatial axes.
    if len(bounds) == 3 and len(axes) == 3 and axes[-1] == "velocity":
        bounds, include = bounds[:2], include[:2]
    edges = tuple(_lengths(x) for x in bounds)
    if not 1 <= len(edges) <= 3 or any(e.ndim != 1 or len(e) < 2 or np.any(np.diff(e) <= 0) for e in edges):
        raise ValueError("Supply one to three strictly increasing grid axes.")
    data = result[field]
    raw = np.asarray(data)
    dim = len(edges)
    if raw.shape[:dim] != tuple(len(e) - 1 for e in edges) or raw.dtype.kind not in "iuf":
        raise ValueError("Field shape must match the spatial grid.")
    if np.ma.isMaskedArray(data):
        raw = np.where(np.ma.getmaskarray(data), np.nan, raw)
    xyz = _points(points, dim)
    q = xyz.reshape(-1, dim).copy()
    periodic = result.get("periodic", False)
    inside = np.ones(len(q), dtype=bool)
    for coord, edge, right in zip(q.T, edges, include, strict=True):
        if periodic:
            coord[:] = (coord - edge[0]) % (edge[-1] - edge[0]) + edge[0]
        else:
            inside &= (coord >= edge[0]) & ((coord <= edge[-1]) if right else (coord < edge[-1]))
    tail = raw.shape[dim:]
    flat = raw.reshape(-1, *tail)
    out = np.zeros((len(q), *tail))
    out[~inside] = np.nan
    selected = np.flatnonzero(inside)
    for row, cell, fraction in _stencil(q[inside], edges, method, periodic, batch=_BATCH):
        out[selected[row]] += _scale(flat[cell], fraction)
    return SimArray(out.reshape(xyz.shape[:-1] + tail), data.units if units.has_unit(data) else "1")


def _sample_sph(
    sim: SimSnap, points: np.ndarray, values: np.ndarray, smooth_field: str, box: float | None, normalize: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Accumulate all components with one spatial search and one coverage measure."""
    pos, scale = coordinates(sim, None)
    h = gas_scalar(sim, smooth_field, "kpc", positive=True)
    volume = gas_volume(sim) / units.kpc.in_units("cm") ** 3
    pairs = _kernel_pairs(pos * scale, h, points, box)
    total, norm = _accumulate(values, pairs, len(points), volume)
    return (_mean(total, norm) if normalize else total), norm
