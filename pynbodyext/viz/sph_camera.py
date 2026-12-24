"""Adapt finite particle-kernel intersections to the shared camera reductions."""

from collections.abc import Mapping, Sequence
from itertools import chain
from typing import Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap
from scipy.spatial import cKDTree

from pynbodyext.calculate import Observation, View
from pynbodyext.imaging.image import ImageData
from pynbodyext.imaging.volume import Camera
from pynbodyext.imaging.volume._observation import observe
from pynbodyext.imaging.volume.render import _check_batch_size, _Segments
from pynbodyext.properties.observing import sightlines
from pynbodyext.util.arrays import array_unit_source, lengths_in_kpc
from pynbodyext.util.rays import projection_statistic
from pynbodyext.util.voronoi import scalar_column

_PAIR_BUDGET = 1 << 18


def _physical(values: Any, name: str, size: int, unit: str) -> np.ndarray:
    """Resolve particle geometry in one physical frame before detaching the source."""
    if np.ma.is_masked(values):
        raise ValueError(f"SPH {name} cannot be masked.")
    source = array_unit_source(values)
    data = np.asarray(source)
    if data.shape != (size,) or data.dtype.kind not in "iuf":
        raise ValueError(f"Supply one real {name} per particle.")
    result = data.astype(float, copy=True)
    if units.has_unit(source):
        context = source.conversion_context() if hasattr(source, "conversion_context") else {}
        result *= source.units.ratio(unit, **context)
    if not np.isfinite(result).all():
        raise ValueError(f"SPH {name} must be finite.")
    return result


class _ProjectedSupport:
    """Conservatively shortlist overlapping kernels for one observer or parallel detector."""

    def __init__(self, camera: Camera, positions: np.ndarray, smooth: np.ndarray, volume: np.ndarray) -> None:
        self.camera = camera
        self.positions = positions
        self.smooth = smooth
        self.volume = volume
        self.axes = np.stack((camera.horizontal, camera.vertical))
        relative = positions - camera.center
        support = 2 * smooth
        # Endpoints are world positions. Roundoff in a large translation
        # can put them just beyond the nominal slab or radial interval.
        scale = np.linalg.norm(camera.center) + camera.depth + (camera.near or 0)
        margin = 32 * np.finfo(float).eps * scale
        if camera.projection == "orthographic":
            points = relative @ self.axes.T
            radius = support
            # The actual slab endpoints also contain transverse offsets.
            # Include their rounding and any residual projection of the
            # detector axes on the normal when north is nearly parallel.
            half_span = np.array([float(edge[-1]) for edge in camera.edges])
            margin += half_span @ (np.abs(self.axes @ camera.normal) + 32 * np.finfo(float).eps)
            visible = np.abs(relative @ camera.normal) <= support + camera.depth / 2 + margin
        else:
            distance = np.linalg.norm(relative, axis=1)
            visible = (distance + support >= camera.near - margin) & (
                distance - support <= camera.near + camera.depth + margin
            )
            points = relative / np.where(distance > 0, distance, 1.0)[:, None]
            # A sphere outside the observer subtends a cap with sin(theta) = 2h / d.
            # Its chord is at most sqrt(2) sin(theta). Keep the full sky inside a kernel.
            radius = np.full(len(distance), 2.0)
            np.divide(np.sqrt(2.0) * support, distance, out=radius, where=distance > support)
        # Each tree uses its largest support. Group by powers of two so one
        # nearby particle cannot force a full scan for every narrow footprint.
        selected = np.flatnonzero(visible & (volume > 0))
        self.size = len(selected)
        self.groups: list[tuple[cKDTree, np.ndarray, float]] = []
        exponent = np.frexp(radius[selected])[1]
        for level in np.unique(exponent):
            rows = selected[exponent == level]
            self.groups.append((cKDTree(points[rows]), rows, float(radius[rows].max())))

    def _coordinates(self, start: np.ndarray, end: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Bound the projected segment, including rounding in the two world endpoints."""
        a, b = start - self.camera.center, end - self.camera.center
        if self.camera.projection == "orthographic":
            points = b @ self.axes.T
            drift = np.linalg.norm(a @ self.axes.T - points, axis=1)
            scale = np.maximum(np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1))
        else:
            points = b / np.linalg.norm(b, axis=1)[:, None]
            length = np.linalg.norm(a, axis=1)[:, None]
            near = np.divide(a, length, out=points.copy(), where=length > 0)
            drift = np.linalg.norm(near - points, axis=1)
            scale = np.ones(len(start))
        return points, drift + 32 * np.finfo(float).eps * scale

    def batch_limit(self, requested: int) -> int:
        """Cap candidate lists by their largest row, allowing one very crowded ray."""
        total = int(np.prod(self.camera.resolution))
        step = min(requested, total, _PAIR_BUDGET)
        if step * self.size <= _PAIR_BUDGET:
            return step
        peak = 1
        for first in range(0, total, step):
            points, pad = self._coordinates(*self.camera.rays(first, min(first + step, total)))
            counts = np.zeros(len(pad), dtype=np.intp)
            for tree, _, radius in self.groups:
                counts += tree.query_ball_point(points, radius + pad, return_length=True)
            peak = max(peak, int(counts.max()))
        return min(step, max(1, _PAIR_BUDGET // peak))

    def _candidates(self, start: np.ndarray, end: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        points, pad = self._coordinates(start, end)
        rays, particles = [], []
        for tree, rows, radius in self.groups:
            found = tree.query_ball_point(points, radius + pad, return_sorted=False)
            counts = np.fromiter(map(len, found), dtype=np.intp, count=len(found))
            if not counts.any():
                continue
            rays.append(np.repeat(np.arange(len(start)), counts))
            particles.append(rows[np.fromiter(chain.from_iterable(found), dtype=np.intp, count=int(counts.sum()))])
        if not rays:
            return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.intp)
        return np.concatenate(rays), np.concatenate(particles)

    def trace(self, first: int, stop: int) -> _Segments:
        """Integrate the spline on the exact clipped chord, once for all requested maps."""
        start, end = self.camera.rays(first, stop)
        length = np.linalg.norm(end - start, axis=1)
        ray, row = self._candidates(start, end)
        direction = ((end - start) / length[:, None])[ray]
        # Measure both signed distances directly. Subtracting a nearly full
        # chord from its length can lose an entire small kernel at the far end.
        delta = self.positions[row] - start[ray]
        far = self.positions[row] - end[ray]
        distance = np.einsum("ij,ij->i", delta, direction)
        offset = np.einsum("ij,ij->i", far, direction)
        closer = np.abs(offset) < np.abs(distance)
        delta[closer] = far[closer]
        along = np.where(closer, offset, distance)
        h = self.smooth[row]
        impact = np.linalg.norm(delta - along[:, None] * direction, axis=1) / h
        extent = np.sqrt(np.maximum(0.0, 4.0 - impact**2))
        lo = np.maximum(-distance / h, -extent)
        hi = np.minimum(-offset / h, extent)
        hit = np.flatnonzero(lo < hi)
        # Stable input order at a fixed depth makes reductions independent of tree layout.
        hit = hit[np.lexsort((row[hit], distance[hit], ray[hit]))]
        row, ray = row[hit], ray[hit]
        paths = np.empty(0)
        if len(hit):
            paths = self.volume[row] * sightlines._integrate(impact[hit], lo[hit], hi[hit], h[hit])
            if not np.isfinite(paths).all():
                raise ValueError("SPH effective lengths must be finite.")
            keep = paths > 0
            paths, row, ray = paths[keep], row[keep], ray[keep]
        offsets = np.cumsum(np.r_[0, np.bincount(ray, minlength=len(start))], dtype=np.intp)
        return (row,), paths, offsets, length


class _SPHVolume:
    """Detached gas columns with one cubic-spline smoothing length per particle."""

    def __init__(self, gas: SimSnap | Mapping[str, Any], fields: Sequence[str], smooth: str) -> None:
        if isinstance(gas, SimSnap):
            if len(gas.gas) != len(gas):
                raise ValueError("Select gas before measuring an SPH camera.")
        elif not isinstance(gas, Mapping) or not {"pos", "mass", "rho"} <= gas.keys():
            raise TypeError("Supply a gas selection or particle columns for an SPH camera.")
        if not isinstance(smooth, str) or not smooth.strip() or smooth in ("rho", "mass", "pos"):
            raise ValueError("Supply the smoothing length field name.")
        if isinstance(fields, str):
            fields = (fields,)
        if not isinstance(fields, Sequence) or any(not isinstance(k, str) or not k.strip() for k in fields):
            raise ValueError("Supply a sequence of scalar SPH field names.")
        if len(set(fields)) != len(fields):
            raise ValueError("Supply distinct field names.")
        self.positions = lengths_in_kpc(gas["pos"]).copy()
        if self.positions.ndim != 2 or self.positions.shape[1] != 3:
            raise ValueError("Supply SPH positions of shape (N, 3).")
        size = len(self.positions)
        self.smooth = _physical(gas[smooth], smooth, size, "kpc")
        mass = _physical(gas["mass"], "mass", size, "Msol")
        rho = _physical(gas["rho"], "rho", size, "Msol kpc^-3")
        if np.any(self.smooth <= 0) or np.any(rho <= 0) or np.any(mass < 0):
            raise ValueError("Supply positive smoothing lengths and density and nonnegative particle mass.")
        self.volume = mass / rho
        if not np.isfinite(self.volume).all() or np.any((mass > 0) & (self.volume == 0)):
            raise ValueError("SPH particle volumes exceed floating-point range.")
        self.fields = {"rho": SimArray(rho, "Msol kpc^-3", copy=False)}
        for key in fields:
            if key == "mass":
                self.fields[key] = SimArray(mass, "Msol", copy=False)
            elif key == smooth:
                self.fields[key] = SimArray(self.smooth, "kpc", copy=False)
            elif key != "rho":
                values = gas[key]
                array_unit_source(values)
                if np.shape(values) != (size,):
                    raise ValueError(f"Supply one scalar {key} per SPH particle.")
                self.fields[key] = scalar_column(values, size)

    def validate(self, request: View) -> dict[str, SimArray]:
        """Validate geometry and requested fields before building a spatial index."""
        request._check_outputs()
        if request.transfer is not None or any(
            mode in ("peak_depth", "coverage") for _, mode, *_ in request.projections
        ):
            raise ValueError("Overlapping SPH kernels do not define coverage, peak depth or ordered rendering.")
        if any(key in self.fields for key in request._vector_fields):
            raise ValueError("A projected vector component would shadow a physical SPH field.")
        return {name: self.fields[name] for name in request.source_fields}

    def observe(self, request: View, *, batch_size: int) -> Observation:
        """Use effective lengths for additive and normalized particle statistics."""
        _check_batch_size(batch_size)
        fields = self.validate(request)
        support = _ProjectedSupport(request.camera, self.positions, self.smooth, self.volume)
        images, _ = observe(
            fields,
            request.camera,
            request.projections,
            None,
            None,
            support.batch_limit(int(batch_size)),
            vectors=request._vector_fields,
            trace_override=support.trace,
        )
        return request._result(images, None, geometry="sph")

    def project(
        self,
        camera: Camera,
        *,
        field: str = "rho",
        statistic: str = "integral",
        weight_field: str | None = None,
        batch_size: int = 4096,
    ) -> ImageData:
        """Return one scalar map with the same finite support as observe."""
        mode = projection_statistic(statistic, weight_field)
        request = View(camera, ((field, mode, field, weight_field),))
        return self.observe(request, batch_size=batch_size).image(field)
