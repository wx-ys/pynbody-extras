"""Trace straight finite rays through the Euclidean cells of a set of sites."""

from collections.abc import Callable
from typing import Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray
from scipy.spatial import cKDTree

from .arrays import lengths_in_kpc, physical_unit, scalar_in_units


def _geometry_values(values: Any) -> Any:
    # A MaskedArray around a SimArray can hide both units and conversion context.
    if np.ma.is_masked(values):
        raise ValueError("Voronoi generators and box lengths cannot be masked.")
    return values.data if np.ma.isMaskedArray(values) and not units.has_unit(values) else values


def box_lengths(boxsize: Any) -> np.ndarray:
    """Validate a physical scalar or xyz period in kpc."""
    side = lengths_in_kpc(_geometry_values(boxsize))
    if side.shape not in ((), (3,)) or np.any(side <= 0):
        raise ValueError("Supply a positive box length or three positive lengths.")
    return side


def prepare_sites(positions: Any, boxsize: Any = None) -> tuple[np.ndarray, np.ndarray | None]:
    """Detach distinct generators and optional periodic lengths in physical kpc."""
    positions = _geometry_values(positions)
    sites = lengths_in_kpc(positions).copy()
    if sites.ndim != 2 or sites.shape[1] != 3 or len(sites) == 0:
        raise ValueError("Supply a nonempty (n, 3) array of Voronoi generators.")
    side = None
    if boxsize is not None:
        if isinstance(boxsize, str) or units.is_unit(boxsize):
            context = positions.conversion_context() if hasattr(positions, "conversion_context") else {}
            boxsize = scalar_in_units(boxsize, "kpc", "boxsize", **context)
        lengths = box_lengths(boxsize)
        side = np.repeat(lengths, 3) if lengths.ndim == 0 else lengths.copy()
        sites %= side
        sites[sites == side] = 0.0
    if len(np.unique(sites, axis=0)) != len(sites):
        raise ValueError("Voronoi generators must be distinct, including modulo boxsize.")
    return sites, side


def scalar_column(field: Any, size: int) -> SimArray:
    """Copy one physical scalar per site and represent masked values with NaN."""
    data = field.data if np.ma.isMaskedArray(field) and not units.has_unit(field) else field
    raw = np.asarray(data)
    if raw.shape != (size,) or raw.dtype.kind not in "iuf":
        raise ValueError("Supply one real value per Voronoi site.")
    target = units.Unit("1")
    values = raw.astype(float, copy=True)
    if units.has_unit(data):
        target = physical_unit(data.units)
        context = data.conversion_context() if hasattr(data, "conversion_context") else {}
        values *= data.units.ratio(target, **context)
    if np.ma.isMaskedArray(field):
        values[np.ma.getmaskarray(field)] = np.nan
    return SimArray(values, target, copy=False)


def _native_voronoi() -> Callable[..., Any] | None:
    """Older extensions keep tracing with the SciPy tree."""
    try:
        from pynbodyext import _native
    except ImportError:
        return None
    return getattr(_native, "VoronoiIndex", None)


def _dot(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.einsum("ij,ij->i", a, b)


def _pack(
    rows: list[np.ndarray], cuts: list[np.ndarray], ids: list[np.ndarray], distance: np.ndarray
) -> tuple[tuple[np.ndarray, ...], np.ndarray, np.ndarray, np.ndarray]:
    """Group transitions by ray and turn distinct entry times into positive lengths."""
    row, cut = np.concatenate(rows), np.concatenate(cuts)
    order = np.lexsort((cut, row))
    row, cut = row[order], cut[order]
    stop = np.r_[cut[1:], 1.0]
    stop[np.r_[row[1:] != row[:-1], True]] = 1.0
    keep = stop > cut
    lengths = (stop[keep] - cut[keep]) * distance[row[keep]]
    offsets = np.r_[0, np.cumsum(np.bincount(row[keep], minlength=len(distance)))]
    return (np.concatenate(ids)[order][keep],), lengths, offsets, distance


class VoronoiIndex:
    """Nearest-site index in physical kpc. Only explicit box lengths repeat space."""

    def __init__(self, positions: Any, boxsize: Any = None) -> None:
        sites, self.side = prepare_sites(positions, boxsize)
        sites.flags.writeable = False
        if self.side is not None:
            self.side.flags.writeable = False
        self.sites = sites
        self.tree = cKDTree(sites, boxsize=self.side)
        factory = _native_voronoi()
        self._native = None if factory is None else factory(sites, self.tree.indices, self.side)

    def _nearest(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        _, ids = self.tree.query(points)
        if np.any(ids >= len(self.sites)):
            raise ValueError("Unresolved generator distances. Recenter or rescale the coordinates.")
        images = self.sites[ids]
        if self.side is not None:
            images += np.rint((points - images) / self.side) * self.side
        return ids, images

    def trace(
        self, start: np.ndarray, end: np.ndarray
    ) -> tuple[tuple[np.ndarray, ...], np.ndarray, np.ndarray, np.ndarray]:
        """Return ordered cell IDs, lengths, ray offsets and requested lengths.

        Each squared distance along a ray is quadratic with the same leading
        coefficient. If two endpoint winners also win at their bisector, no
        third site can win in between. Otherwise subdivide at that new site.
        Only distinct competing images need inspection. A ray can return to
        a different periodic image of its initial cell.
        """
        start, end = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
        if start.ndim != 2 or start.shape[1] != 3 or start.shape != end.shape:
            raise ValueError("Supply matching (N, 3) Voronoi ray endpoints.")
        if self._native is not None:
            result = self._native.trace(start, end)
            if result is not None:
                ids, lengths, offsets, distance = result
                return (ids,), lengths, offsets, distance
        return self._trace_python(start, end)

    def _trace_python(
        self, start: np.ndarray, end: np.ndarray
    ) -> tuple[tuple[np.ndarray, ...], np.ndarray, np.ndarray, np.ndarray]:
        """Reference bisector tracing, including ambiguous endpoint ties."""
        if not len(start):
            return (np.empty(0, dtype=np.intp),), np.empty(0), np.zeros(1, dtype=np.intp), np.empty(0)
        delta = end - start
        distance = np.linalg.norm(delta, axis=1)
        if not np.all(np.isfinite(distance) & (distance > 0)):
            raise ValueError("Ray endpoints must be distinct with finite separation.")
        if self.side is not None and np.any(np.abs(delta) / self.side > 1_000_000):
            raise ValueError("Too many periodic repeats in a single ray.")
        rays = np.arange(len(start))
        initial, p = self._nearest(start)
        last, q = self._nearest(end)
        # Store one transition at each final bisector, then put them in
        # traversal order. Translation to the ray origin reduces cancellation.
        rows, cuts, ids = [rays], [np.zeros(len(rays))], [initial]
        changed = (p != q).any(axis=1)
        rows_active = rays[changed]
        u, v = p[changed] - start[changed], q[changed] - start[changed]
        right = last[changed]
        lo, hi = np.zeros(len(right)), np.ones(len(right))
        transitions = 0
        while len(right):
            d = v - u
            denom = _dot(delta[rows_active], d)
            numer = _dot(u + 0.5 * d, d)
            if np.any(denom < 0) or not np.all(np.isfinite(denom) & np.isfinite(numer)):
                raise ValueError("Cannot resolve Voronoi crossings. Recenter or rescale the coordinates.")
            t = np.clip(np.divide(numer, denom, out=hi.copy(), where=denom > 0), lo, hi)
            pos = t[:, None] * delta[rows_active]
            origin = start[rows_active]
            middle, image = self._nearest(origin + pos)
            w = image - origin
            # Ties at vertices have zero length and add no extra cell.
            du, dv, dw = u - pos, v - pos, w - pos
            best = np.minimum(_dot(du, du), _dot(dv, dv))
            split = (t > lo) & (t < hi) & (_dot(dw, dw) < best * (1 - 8 * np.finfo(float).eps))
            final = ~split
            rows.append(rows_active[final])
            cuts.append(t[final])
            ids.append(right[final])
            transitions += len(right)
            if not split.any():
                break
            if transitions > 8_000_000:
                raise ValueError("Too many Voronoi segments. Reduce batch_size or split the ray.")
            rows_active = np.tile(rows_active[split], 2)
            u, v = np.concatenate((u[split], w[split])), np.concatenate((w[split], v[split]))
            right = np.concatenate((middle[split], right[split]))
            lo, hi = np.concatenate((lo[split], t[split])), np.concatenate((t[split], hi[split]))

        return _pack(rows, cuts, ids, distance)
