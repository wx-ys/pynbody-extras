"""Feed adaptive leaf crossings to the shared camera reductions and gas renderer."""

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
from pynbody.array import SimArray

from pynbodyext.calculate import Observation, View
from pynbodyext.plot.image import ImageData
from pynbodyext.plot.volume import Camera, RenderResult, TransferFunction
from pynbodyext.plot.volume._observation import observe
from pynbodyext.plot.volume.render import _Segments
from pynbodyext.plot.volume.transfer import _volume_kernel
from pynbodyext.properties import leaf_grid
from pynbodyext.util.arrays import lengths_in_kpc


def _native_leaf() -> Callable[..., _Segments | None] | None:
    """Older extensions retain the scalar Python traversal."""
    return _volume_kernel("leaf_segments")


def _check_centers(lo: np.ndarray, hi: np.ndarray, centers: np.ndarray, first: np.ndarray) -> None:
    """Verify the split planes used during traversal against the root bounds."""
    start = 0
    a, b = lo[None, :], hi[None, :]
    tol = 8 * np.finfo(float).eps * np.maximum(np.abs(lo), np.abs(hi))
    while len(a):
        stop = start + len(a)
        mid = a + 0.5 * (b - a)
        if not np.allclose(centers[start:stop], mid, rtol=0, atol=tol):
            raise ValueError("Leaf node centers do not match the root bounds and refinement order.")
        parent = np.flatnonzero(first[start:stop] >= 0)[:, None]
        a = np.where(leaf_grid._OCTANTS, mid[parent], a[parent]).reshape(-1, 3)
        b = np.where(leaf_grid._OCTANTS, b[parent], mid[parent]).reshape(-1, 3)
        start = stop


class LeafVolume:
    """Borrow a measured LeafGrid and freeze its traversal geometry in physical kpc."""

    def __init__(self, source: Mapping[str, Any]) -> None:
        self.tree = dict(source)
        lo, hi = (lengths_in_kpc(source[k]) for k in ("lower", "upper"))
        if (
            lo.shape != (3,)
            or hi.shape != (3,)
            or np.any(hi <= lo)
            or not isinstance(source["periodic"], (bool, np.bool_))
        ):
            raise ValueError("Expected finite xyz leaf bounds and a Boolean periodic flag.")
        centers = lengths_in_kpc(source["node_center"])
        first, index = (np.asarray(source[k]) for k in ("first_child", "leaf_index"))
        if (
            first.ndim != 1
            or len(first) == 0
            or first.dtype.kind != "i"
            or index.dtype.kind != "i"
            or index.shape != first.shape
            or centers.shape != (len(first), 3)
        ):
            raise ValueError("Invalid leaf topology arrays.")
        # LeafGrid stores each generation in parent order. Reject cycles and
        # missing siblings before descending a tree restored from storage.
        branches = np.flatnonzero(first >= 0)
        leaves = np.flatnonzero(first < 0)
        if (
            len(first) != 1 + 8 * len(branches)
            or len(leaves) != len(source["volume"])
            or not np.array_equal(first[branches], 1 + 8 * np.arange(len(branches)))
            or np.any(first[branches] <= branches)
            or not np.array_equal(index[leaves], np.arange(len(leaves)))
        ):
            raise ValueError("Invalid leaf topology or leaf indices.")
        _check_centers(lo, hi, centers, first)
        self.tree.update(
            lower=lo.copy(),
            upper=hi.copy(),
            node_center=centers.copy(),
            first_child=first.astype(np.intp),
            leaf_index=index.astype(np.intp),
        )
        self._edges = tuple(np.array(pair) for pair in zip(lo, hi, strict=True))
        self.names = tuple(
            k
            for k, v in source.items()
            if k not in leaf_grid._RESERVED - {"density", "mass", "volume", "count", "level"}
            and np.shape(v) == (len(leaves),)
            and np.asarray(v).dtype.kind in "iuf"
        )

    def column(self, name: str) -> SimArray:
        if name not in self.names:
            raise ValueError(f"Expected a scalar leaf field, received {name!r}.")
        return leaf_grid._field(self.tree, name)

    def _segments(self, camera: Camera, first: int, stop: int) -> _Segments:
        starts, ends = camera.rays(first, stop)
        kernel = _native_leaf()
        if kernel is not None:
            result = kernel(
                self._edges,
                bool(self.tree["periodic"]),
                self.tree["node_center"],
                self.tree["first_child"],
                self.tree["leaf_index"],
                starts,
                ends,
            )
            if result is not None:
                return result
        rays = [leaf_grid._trace(self.tree, a, b) for a, b in zip(starts, ends, strict=True)]
        lengths = np.concatenate([ray.length for ray in rays])
        ids = np.concatenate([ray.indices[:, 0] for ray in rays])
        offsets = np.cumsum([0, *(len(ray.length) for ray in rays)], dtype=np.intp)
        return (ids,), lengths, offsets, np.array([ray.distance for ray in rays])

    def observe(self, request: View, *, batch_size: int = 4096) -> Observation:
        """Integrate along each leaf path once, including simultaneous rendering."""
        request._check_outputs()
        if (
            isinstance(batch_size, (bool, np.timedelta64))
            or not isinstance(batch_size, (int, np.integer))
            or batch_size < 1
        ):
            raise ValueError("batch_size must be a positive integer.")
        names = {k for _, _, key, weight in request.projections for k in (key, weight) if k is not None}
        transfer = request.transfer
        if transfer is not None:
            names.update(transfer.fields)
        fields = {k: self.column(k) for k in names}
        bounds = {"axes": tuple("xyz"), "edges": self._edges}
        images, frame = observe(
            fields,
            request.camera,
            request.projections,
            transfer,
            None,
            int(batch_size),
            trace_override=lambda first, stop: self._segments(request.camera, first, stop),
            clipped_grid=None if self.tree["periodic"] else bounds,
        )
        return Observation(
            images=images,
            projections=request.projections,
            geometry="leaf",
            camera=request.camera.to_dict(),
            transfer=None if transfer is None else transfer.to_dict(),
            bands=None if frame is None else frame.multiband(request.bands),
            transmittance=None if frame is None else frame.transmittance,
            coverage=None if frame is None else frame.coverage,
        )

    def project(
        self,
        camera: Camera,
        *,
        field: str = "density",
        statistic: str = "integral",
        weight_field: str | None = None,
        batch_size: int = 4096,
    ) -> ImageData:
        from pynbodyext.util.rays import projection_statistic

        statistic = projection_statistic(statistic, weight_field)
        return self.observe(View(camera, ((field, statistic, field, weight_field),)), batch_size=batch_size).image(
            field
        )

    def render(self, camera: Camera, transfer: TransferFunction, *, batch_size: int = 4096) -> RenderResult:
        return self.observe(View(camera).render(transfer), batch_size=batch_size).to_frame()
