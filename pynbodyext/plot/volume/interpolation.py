"""Sample scalar fields on a physical mesh or remap site masses to Cartesian voxels."""

from __future__ import annotations

from functools import cached_property
from math import fsum, prod
from typing import TYPE_CHECKING, Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.util.arrays import increasing_edges, lengths_in_kpc

from . import _sibson
from ._dtfe import DelaunayMesh
from ._interpolation_weights import sample, support
from .cells import _domain
from .voronoi import VoronoiVolume

if TYPE_CHECKING:
    from collections.abc import Iterator

_Weights = tuple[np.ndarray, np.ndarray, np.ndarray]
_Edges = tuple[np.ndarray, ...]
_CACHE_BYTES = 64 << 20


def _positive(value: Any) -> int:
    if isinstance(value, (bool, np.timedelta64)) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError("Use positive integer resolution and batch_size.")
    return int(value)


def grid_spec(resolution: Any, edges: Any) -> tuple[tuple[int, ...] | None, tuple[tuple[float, ...], ...] | None]:
    """Freeze one xyz grid definition in kpc for calculator replay."""
    if (resolution is None) == (edges is None):
        raise ValueError("Supply either resolution or three edge vectors.")
    if edges is None:
        if np.ma.is_masked(resolution):
            raise ValueError("Use an unmasked resolution.")
        sizes = (resolution,) * 3 if np.ndim(resolution) == 0 else tuple(resolution)
        if len(sizes) != 3:
            raise ValueError("Use a scalar or three integer resolutions.")
        return tuple(map(_positive, sizes)), None
    arrays = tuple(increasing_edges(lengths_in_kpc(axis), "edges") for axis in edges)
    if len(arrays) != 3 or any(len(a) < 2 for a in arrays):
        raise ValueError("Supply three physical edge vectors with at least two entries each.")
    return None, tuple(tuple(a.tolist()) for a in arrays)


def _masses(column: SimArray) -> np.ndarray:
    """Bare numerical masses denote solar masses."""
    try:
        scale = 1.0 if column.units == units.Unit("1") else column.units.ratio("Msol")
    except units.UnitsException as exc:
        raise ValueError("The mass column must have mass units.") from exc
    raw = np.asarray(column, dtype=float)
    with np.errstate(over="ignore", under="ignore"):
        values = raw * scale
    if (
        np.any(raw < 0)
        or np.any((raw > 0) & (values <= 0))
        or not np.isfinite(values).all()
        or not np.isfinite(values.sum())
    ):
        raise ValueError("Supply finite nonnegative site masses with a finite total mass.")
    return values


def _centers(edges: _Edges, batch: int) -> Iterator[tuple[slice, np.ndarray, np.ndarray]]:
    widths = tuple(np.diff(e) for e in edges)
    mid = tuple(e[:-1] + w / 2 for e, w in zip(edges, widths, strict=True))
    shape = tuple(map(len, mid))
    count = prod(shape)
    for start in range(0, count, batch):
        stop = min(count, start + batch)
        indices = np.unravel_index(np.arange(start, stop), shape)
        xyz = np.column_stack([a[i] for a, i in zip(mid, indices, strict=True)])
        dv = np.prod([a[i] for a, i in zip(widths, indices, strict=True)], axis=0)
        if not np.all(np.isfinite(dv) & (dv > 0)):
            raise ValueError("Voxel volumes must be finite and positive.")
        yield slice(start, stop), xyz, dv


class MeshInterpolator:
    """Reusable, detached 3-D point sampler for a VoronoiVolume.

    Choose method="natural_neighbor" (Sibson volume transfer) or "dtfe"
    (linear Delaunay tetrahedra). Supply a scalar field, default "rho",
    or mass="mass" for density estimated from site masses. A mass column
    without units is in solar masses. Site coordinates are in physical kpc.

    Natural neighbors on a finite mesh require bounds=(lower, upper).
    DTFE has support on the convex hull. A periodic source uses all three
    box lengths. Only explicit masses enable conservative Cartesian output.
    """

    def __init__(
        self,
        volume: VoronoiVolume,
        *,
        method: str,
        field: str | None = None,
        mass: str | None = None,
        bounds: Any = None,
    ) -> None:
        if not isinstance(volume, VoronoiVolume):
            raise TypeError("Supply a measured Voronoi volume.")
        if method not in ("natural_neighbor", "dtfe"):
            raise ValueError("Choose natural_neighbor or dtfe.")
        if field is not None and mass is not None:
            raise ValueError("Select either a scalar field or a mass column.")
        key = mass if mass is not None else ("rho" if field is None else field)
        if not isinstance(key, str) or not key:
            raise ValueError("Use a nonempty scalar or mass column name.")
        column = volume[key]
        self._mass = None if mass is None else _masses(column)
        self._volume = volume
        self._index = volume._index
        self.method = method
        self.field = key
        self._bounds = None
        self._tetra = None
        if method == "dtfe":
            if bounds is not None:
                raise ValueError("DTFE uses the convex hull or periodic box. Omit bounds.")
            self._tetra = DelaunayMesh(self._index)
        else:
            self._bounds = _domain(self._index, volume._bounds if bounds is None else bounds)
            if volume._bounds is not None and (
                self._bounds is None or not np.array_equal(self._bounds, volume._bounds)
            ):
                raise ValueError("Natural neighbor bounds must match the measured domain.")
        if self._mass is None:
            self.site_values = column.copy()
        else:
            with np.errstate(over="ignore", under="ignore"):
                density = self._mass / np.asarray(self.site_volumes)
            if not np.isfinite(density).all() or np.any((self._mass > 0) & (density == 0)):
                raise ValueError("Unresolved mass density. Rescale the source.")
            self.site_values = SimArray(density, "Msol kpc^-3", copy=False)
        self.site_values.flags.writeable = False

    @cached_property
    def site_volumes(self) -> SimArray:
        """Return Voronoi cell volumes or one quarter of each incident tetrahedron sum."""
        if self._tetra is None:
            return self._volume.cell_geometry(bounds=self._bounds).volumes
        data = SimArray(self._tetra.volumes, "kpc^3", copy=True)
        data.flags.writeable = False
        return data

    def _weights(self, points: np.ndarray) -> _Weights:
        if self._tetra is not None:
            return self._tetra.weights(points)
        return _sibson.weights(self._index, points, self._bounds)

    def sample(self, points: Any, *, batch_size: int = 4096) -> SimArray:
        """Return one point estimate per (..., 3) position. Empty DTFE rows give NaN."""
        batch = _positive(batch_size)
        xyz = lengths_in_kpc(points)
        if xyz.shape[-1:] != (3,):
            raise ValueError("Supply xyz positions with shape (..., 3).")
        flat = np.ascontiguousarray(xyz.reshape(-1, 3))
        values = np.empty(len(flat))
        for first in range(0, len(flat), batch):
            rows = slice(first, first + batch)
            values[rows] = sample(self._weights(flat[rows]), np.asarray(self.site_values))
        return SimArray(values.reshape(xyz.shape[:-1]), self.site_values.units, copy=False)

    def _extent(self) -> np.ndarray:
        if self._index.side is not None:
            return np.array([np.zeros(3), self._index.side])
        if self._bounds is not None:
            return self._bounds
        sites = self._index.sites
        return np.array([sites.min(axis=0), sites.max(axis=0)])

    def _check_extent(self, edges: _Edges, conservative: bool) -> bool:
        low, high = np.array([(e[0], e[-1]) for e in edges]).T
        if self._index.side is not None:
            # Include the uncertainty in subtracting a translated origin.
            # Reject grids whose absolute coordinates cannot resolve a period.
            side = self._index.side
            rounding = np.spacing(np.abs(low)) + np.spacing(np.abs(high))
            tolerance = np.minimum(8 * np.finfo(float).eps * side + rounding, 1e-12 * side)
            full = np.all(np.abs((high - low) - side) <= tolerance)
            if conservative and not full:
                raise ValueError("Conservation requires exactly one complete periodic box.")
            return bool(full)
        lower, upper = self._extent()
        if conservative and (np.any(low > lower) or np.any(high < upper)):
            raise ValueError("Conservation requires the complete mesh domain.")
        if self._bounds is not None and (np.any(low < lower) or np.any(high > upper)):
            raise ValueError("The grid extends outside finite natural neighbor bounds.")
        return False

    def cartesian(
        self, *, resolution: Any = None, edges: Any = None, conservative: bool | None = None, batch_size: int = 4096
    ) -> tuple[SimArray, _Edges, bool]:
        """Return an xyz array, kpc edges and periodic flag for a Cartesian volume.

        By default a mass column gives a conservative density grid. A scalar
        field gives center samples. A cropped point grid loses periodicity.
        """
        batch = _positive(batch_size)
        if conservative is None:
            conservative = self._mass is not None
        if not isinstance(conservative, bool):
            raise TypeError("conservative must be a Boolean.")
        if conservative and self._mass is None:
            raise ValueError("A conservative remap requires an explicit mass column.")
        sizes, fixed = grid_spec(resolution, edges)
        if fixed is None:
            assert sizes is not None
            axes = tuple(
                increasing_edges(np.linspace(a, b, n + 1), "edges")
                for (a, b), n in zip(self._extent().T, sizes, strict=True)
            )
        else:
            axes = tuple(np.asarray(e) for e in fixed)
        periodic = self._check_extent(axes, conservative)
        shape = tuple(len(e) - 1 for e in axes)
        output = np.empty(prod(shape))
        if conservative:
            self._remap(axes, batch, output)
        else:
            for rows, xyz, _ in _centers(axes, batch):
                output[rows] = sample(self._weights(xyz), np.asarray(self.site_values))
        return SimArray(output.reshape(shape), self.site_values.units, copy=False), axes, periodic

    def _remap(self, edges: _Edges, batch: int, output: np.ndarray) -> None:
        """Integrate each discrete basis independently, keeping a bounded cache of sparse rows."""
        assert self._mass is not None
        norm = np.zeros_like(self._mass)
        correction = np.zeros_like(norm)
        cache: dict[int, _Weights] = {}
        remaining = _CACHE_BYTES
        for rows, xyz, dv in _centers(edges, batch):
            csr = self._weights(xyz)
            self._accumulate(csr, dv, norm, correction)
            size = sum(a.nbytes for a in csr)
            if size <= remaining:
                cache[rows.start] = csr
                remaining -= size
        amplitudes = np.zeros_like(norm)
        with np.errstate(over="ignore", under="ignore"):
            np.divide(self._mass, norm, out=amplitudes, where=norm > 0)
        lost = (self._mass > 0) & (norm > 0) & (amplitudes == 0)
        if np.any(lost) or not np.all(np.isfinite(amplitudes)) or not np.all(np.isfinite(norm)):
            raise ValueError("Unresolved mass support. Rescale the source or grid.")
        missing = (norm == 0) & (self._mass > 0)
        output.fill(0.0)
        if np.any(missing):
            self._deposit_missing(edges, output, missing)
        subtotals = []
        for rows, xyz, dv in _centers(edges, batch):
            offsets, ids, w = cache.pop(rows.start) if rows.start in cache else self._weights(xyz)
            result = sample((offsets, ids, w), amplitudes)
            result[np.diff(offsets) == 0] = 0
            output[rows] += result
            subtotals.append(float(np.sum(output[rows] * dv)))
        if not np.isclose(fsum(subtotals), self._mass.sum(), atol=0, rtol=2e-12):
            raise ValueError("The grid cannot represent the input mass. Rescale the source or grid.")

    @staticmethod
    def _accumulate(csr: _Weights, dv: np.ndarray, norm: np.ndarray, correction: np.ndarray) -> None:
        """Avoid a full site-sized reduction per small batch on large meshes."""
        offsets, ids, w = csr
        selected: slice | np.ndarray
        if len(norm) > 8 * len(ids):
            selected, local = np.unique(ids, return_inverse=True)
            partial = support((offsets, local.ravel(), w), dv, len(selected))
        else:
            selected = slice(None)
            partial = support(csr, dv, len(norm))
        increment = partial - correction[selected]
        old = norm[selected]
        total = old + increment
        correction[selected] = (total - old) - increment
        norm[selected] = total

    def _deposit_missing(self, edges: _Edges, output: np.ndarray, missing: np.ndarray) -> None:
        """A coarse grid may miss the entire support of an individual basis."""
        assert self._mass is not None
        xyz = self._index.sites[missing]
        if self._index.side is not None:
            low = np.array([e[0] for e in edges])
            xyz = (xyz - low) % self._index.side + low
        cell = tuple(
            np.clip(np.searchsorted(e, q, side="right") - 1, 0, len(e) - 2) for e, q in zip(edges, xyz.T, strict=True)
        )
        dv = np.prod([np.diff(e)[i] for e, i in zip(edges, cell, strict=True)], axis=0)
        shape = tuple(len(e) - 1 for e in edges)
        density = self._mass[missing] / dv
        if not np.all(np.isfinite(density) & (density > 0)):
            raise ValueError("Unresolved mass in a coarse voxel. Rescale the source or grid.")
        np.add.at(output.reshape(shape), cell, density)
