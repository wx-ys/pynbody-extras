"""Cross-check adaptive native traversal with the scalar leaf geometry."""

import numpy as np
import pynbody
import pytest
from native_helpers import require_native
from pynbody.array import SimArray

from pynbodyext import viz
from pynbodyext.kernels import leaf_grid
from pynbodyext.properties import LeafGrid
from pynbodyext.viz import leaves


def _kernel():
    require_native()
    from pynbodyext import _native

    return _native.leaf_segments


def _tree(periodic=False, width=2.0):
    p = pynbody.new(gas=5)
    p["pos"] = SimArray(
        np.array([[0.04, 0.1, 0.1], [0.08, 0.1, 0.1], [0.16, 0.1, 0.1], [0.48, 0.4, 0.3], [0.9, 0.9, 0.7]])
        * width
        * 1000,
        "pc",
    )
    p["mass"] = SimArray([1.0, 2.0, 3.0, 4.0, 5.0], "Msol")
    return LeafGrid([0] * 3, [width] * 3, min_depth=1, max_depth=6, max_particles=1, periodic=periodic)(p)


def _inputs(tree):
    edges = tuple(np.array(edge, dtype=float) for edge in zip(tree["lower"], tree["upper"], strict=True))
    return edges, tree["periodic"], np.asarray(tree["node_center"]), tree["first_child"], tree["leaf_index"]


@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("width", [0.1, 2.0])
def test_native_order_corners_grazing_reversed_and_multi_image(periodic, width):
    kernel = _kernel()
    tree = _tree(periodic, width)
    a = [[-1, -1, -1], [0, 1, 0], [1, 0, 0], [3, 3, 3], [-2, 0.1, 0.1], [1, 1, 1], [0, 5, 0.2], [0.1, 0.1, 0.1]]
    b = [[2, 2, 2], [1, 1, 0], [1, 0.5, 1], [4, 4, 4], [4, 0.1, 0.1], [0, 0, 0], [1, 5, 0.2], [0.2, 0.1, 0.1]]
    u, v = np.random.default_rng(661).uniform(-2, 3, size=(2, 40, 3))
    starts, ends = ((np.vstack((anchors, points)) * width)[::-1] for anchors, points in ((a, u), (b, v)))
    starts.flags.writeable = ends.flags.writeable = False
    (ids,), lengths, offsets, distances = kernel(*_inputs(tree), starts, ends)
    expected = [leaf_grid._trace(tree, x, y) for x, y in zip(starts, ends, strict=True)]
    np.testing.assert_array_equal(offsets, np.cumsum([0] + [len(r.length) for r in expected]))
    np.testing.assert_array_equal(ids, np.concatenate([r.indices[:, 0] for r in expected]))
    np.testing.assert_allclose(lengths, np.concatenate([r.length for r in expected]), rtol=2e-13, atol=1e-14)
    np.testing.assert_allclose(distances, [r.distance for r in expected], rtol=1e-15)


@pytest.mark.parametrize("periodic", [False, True])
def test_observe_uses_one_native_traversal_per_batch(monkeypatch, periodic):
    kernel = _kernel()
    source = viz.scene(_tree(periodic))
    cam = viz.Camera([1] * 3, [1, -1, 2], (3, 4), 5, (7, 5))
    tf = (
        viz.TransferFunction()
        .constant(color="red", weight_field="density", reference="1 Msol kpc^-3")
        .opacity("density", reference=2)
    )
    view = (
        viz.view(cam)
        .integral("density")
        .mean("level", weight="mass")
        .coverage("density")
        .peak_depth("density")
        .std("density")
        .render(tf)
    )
    calls = []

    def trace(*args):
        out = kernel(*args)
        assert out is not None
        calls.append(len(out[3]))
        return out

    with monkeypatch.context() as native:
        native.setattr(leaves, "_native_leaf", lambda: trace)
        native.setattr(leaf_grid, "_trace", lambda *_: pytest.fail("Unexpected scalar fallback"))
        rendered = source.observe(view, batch_size=8)
    assert calls == [8, 8, 8, 8, 3]
    monkeypatch.setattr(leaves, "_native_leaf", lambda: None)
    ref = source.observe(view, batch_size=19)
    for name, *_ in view.projections:
        assert rendered.image(name).units == ref.image(name).units
        np.testing.assert_allclose(rendered.image(name).data, ref.image(name).data, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(rendered.to_frame().rgb, ref.to_frame().rgb, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(rendered.transmittance, ref.transmittance, rtol=1e-12, atol=1e-12)


def test_native_decline_replays_python(monkeypatch):
    scene = viz.scene(_tree())
    cam = viz.Camera((1, 0.2, 0.2), (1, 0, 0), 1, 3, 1)
    monkeypatch.setattr(leaves, "_native_leaf", lambda: lambda *_: None)
    x = scene.project(cam).data
    assert np.isfinite(x).all() and x[0, 0] > 0


def test_native_rejects_malformed_geometry_and_buffers():
    kernel = _kernel()
    edges, periodic, centers, first, index = _inputs(_tree())
    start = np.zeros((1, 3))
    end = np.ones((1, 3))

    def trace(c=centers, f=first, i=index, a=start, b=end):
        return kernel(edges, periodic, c, f, i, a, b)

    for bad in (end[:, :2], end[:0], start, np.full_like(end, np.inf)):
        with pytest.raises(ValueError):
            trace(b=bad)
    for bad in (centers[:-1], centers[:, :2]):
        with pytest.raises(ValueError):
            trace(c=bad)
    for pointer in (0, np.iinfo(np.intp).max):
        broken = first.copy()
        broken[0] = pointer
        with pytest.raises(ValueError):
            trace(f=broken)
    with pytest.raises(ValueError):
        trace(i=np.full_like(index, -1))
    misaligned = np.ndarray(start.shape, dtype=float, buffer=bytearray(start.nbytes + 1), offset=1)
    assert trace(a=misaligned) is None
    with pytest.raises(TypeError):
        trace(i=index.astype(float))
