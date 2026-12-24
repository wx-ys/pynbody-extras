"""Feed adaptive leaf crossings to the shared camera reductions and gas renderer."""

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
from pynbody.array import SimArray

from pynbodyext.calculate import Observation, View
from pynbodyext.imaging.image import ImageData
from pynbodyext.imaging.volume import Camera, RenderResult, TransferFunction
from pynbodyext.imaging.volume._observation import observe
from pynbodyext.imaging.volume.render import _check_batch_size, _Segments
from pynbodyext.imaging.volume.transfer import _volume_kernel
from pynbodyext.properties.spatial import leaf_grid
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
    """Borrow a measured LeafGrid and freeze its traversal geometry in physical kpc.

    Parameters
    ----------
    source : Mapping
        Measured LeafGrid with node topology, bounds and leaf-aligned fields.

    Returns
    -------
    LeafVolume
        Adaptive volume with physical geometry and borrowed leaf columns.

    See Also
    --------
    scene : Wrap a measured tree using this adapter.

    Notes
    -----
    Rays accumulate each leaf's contribution over its own path length. Recreate
    this adapter if the tree changes. The caller must supply measured leaf values
    aligned with the topology.

    Examples
    --------
    Use a measured tree covering [0, 3] kpc on all axes with a unit density rho.
    Let cam traverse the first 2 kpc.

    >>> from pynbodyext import viz
    >>> import numpy as np
    >>> v = viz.LeafVolume(tree)
    >>> m = viz.scene(v).observe(viz.view(cam).integral("rho", name="I"))
    >>> assert np.allclose(m.image("I").data, 2)
    """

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
        """Read a named scalar field from the leaf grid after validating its name."""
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
        _check_batch_size(batch_size)
        if any(key in self.names for key in request._vector_fields):
            raise ValueError("A projected vector component would shadow a physical input column.")
        fields = {k: self.column(k) for k in request.source_fields}
        bounds = {"axes": tuple("xyz"), "edges": self._edges}
        images, frame = observe(
            fields,
            request.camera,
            request.projections,
            request.transfer,
            None,
            int(batch_size),
            vectors=request._vector_fields,
            trace_override=lambda first, stop: self._segments(request.camera, first, stop),
            clipped_grid=None if self.tree["periodic"] else bounds,
        )
        return request._result(images, frame, geometry="leaf")

    def project(
        self,
        camera: Camera,
        *,
        field: str = "density",
        statistic: str = "integral",
        weight_field: str | None = None,
        batch_size: int = 4096,
    ) -> ImageData:
        """Reduce a scalar leaf field along camera rays into a detector image, integrating by default."""
        from pynbodyext.util.rays import projection_statistic

        statistic = projection_statistic(statistic, weight_field)
        return self.observe(View(camera, ((field, statistic, field, weight_field),)), batch_size=batch_size).image(
            field
        )

    def render(self, camera: Camera, transfer: TransferFunction, *, batch_size: int = 4096) -> RenderResult:
        """Apply a transfer function to the leaf volume and return the rendered camera frame."""
        return self.observe(View(camera).render(transfer), batch_size=batch_size).to_frame()
