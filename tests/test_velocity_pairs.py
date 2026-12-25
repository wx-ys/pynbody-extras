"""Check the streamed neighbour source against independent all-pair measurements."""

import numpy as np
import pynbody
import pytest
from pynbody.kdtree import KDTree

from pynbodyext.extensions.properties import turbulence
from pynbodyext.properties.turbulence import VelocityStructureFunction


def _sample(n):
    rng = np.random.default_rng(18)
    sim = pynbody.new(gas=n)
    sim["pos"].units, sim["vel"].units = "kpc", "km s^-1"
    sim["pos"][:] = rng.random((n, 3))
    sim["vel"][:] = rng.normal(size=(n, 3))
    return sim


def test_private_tree_borrows_strided_positions_and_leaves_sph_intact(monkeypatch):
    sim = _sample(166)
    sim.build_tree(num_threads=1)
    cached = sim.kdtree
    smoothing = np.full(len(sim), 0.04)
    cached.set_array_ref("smooth", smoothing)
    position = np.asarray(sim["pos"])
    original = position.copy()
    calls = []
    build, pairs = KDTree.__init__, KDTree.pair_blocks

    def init(self, pos, mass, **options):
        assert np.shares_memory(pos, position)
        build(self, pos, mass, **options)

    def blocks(self, **options):
        assert self is not cached
        assert options["mode"] == "symmetric" and options["reuse_buffer"]
        assert options["num_threads"] == 1
        for block in pairs(self, **options):
            calls.append(len(block[0]))
            yield block

    monkeypatch.setattr(KDTree, "__init__", init)
    monkeypatch.setattr(KDTree, "pair_blocks", blocks)
    monkeypatch.setattr(turbulence, "_BATCH", 29)
    data = VelocityStructureFunction([0, 0.4])(sim[::2])
    assert len(calls) > 1 and max(calls) <= 29
    assert sum(calls) == data["count"].sum()
    assert sim.kdtree is cached and cached.get_array_ref("smooth") is smoothing
    np.testing.assert_array_equal(position, original)
    np.testing.assert_array_equal(smoothing, 0.04)


@pytest.mark.parametrize("box", [None, 1.0])
@pytest.mark.parametrize("order", [1, 2, 3])
def test_pair_moments_match_all_pairs_across_ties_and_block_boundaries(box, order, monkeypatch):
    sim = _sample(100)
    xyz = np.asarray(sim["pos"])
    xyz[:5] = np.array([[0, 0, 0], [0, 0, 0], [0.5, 0.25, 0], [0.25, 0, 0], [0.75, 0, 0]])
    velocity = np.asarray(sim["vel"])
    edges = [0, 0.01, 0.25, 0.5, 0.75]
    monkeypatch.setattr(turbulence, "_BATCH", 73)
    result = VelocityStructureFunction(edges, box_size=box, order=order)(sim)

    i, j = np.triu_indices(len(sim), 1)
    dr = xyz[j] - xyz[i]
    if box is not None:
        dr -= box * np.rint(dr / box)
    length = np.linalg.norm(dr, axis=1)
    dv = velocity[j] - velocity[i]
    for k, (low, high) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
        keep = (length > 0) & (length >= low) & (length < high)
        assert result["count"][k] == np.count_nonzero(keep)
        unit = dr[keep] / length[keep, None]
        along = (dv[keep] * unit).sum(axis=1)
        values = {
            "total": np.linalg.norm(dv[keep], axis=1),
            "longitudinal": np.abs(along),
            "transverse": np.linalg.norm(dv[keep] - along[:, None] * unit, axis=1),
        }
        for name, value in values.items():
            expected = np.mean(value**order) if len(value) else np.nan
            np.testing.assert_allclose(result[name][k], expected, rtol=1e-12, atol=1e-14)


def test_periodic_cut_uses_the_original_minimum_image_rounding():
    # A search that shifts the centre first can overestimate this pair's
    # separation by two ulps compared with wrapping the displacement.
    sim = _sample(100)
    xyz = np.asarray(sim["pos"])
    i, j = np.triu_indices(len(sim), 1)
    dx = xyz[j] - xyz[i]
    lengths = np.linalg.norm(dx - np.rint(dx), axis=1)
    r = lengths[(i == 7) & (j == 23)][0]
    result = VelocityStructureFunction([0, r, np.nextafter(r, np.inf)], box_size=1.0)(sim)
    np.testing.assert_array_equal(result["count"], [np.count_nonzero(lengths < r), 1])


@pytest.mark.parametrize("layout", ["fortran", "reversed"])
def test_native_displacements_respect_component_strides(layout):
    xyz = np.random.default_rng(38).random((100, 3))
    xyz = np.asfortranarray(xyz) if layout == "fortran" else xyz[::-1, ::-1]
    xyz.flags.writeable = False
    count = 0
    for i, j, dr in turbulence._pairs(xyz, None, 2.0):
        np.testing.assert_array_equal(dr, xyz[j] - xyz[i])
        count += len(i)
    assert count == len(xyz) * (len(xyz) - 1) // 2


def test_empty_selection_has_no_neighbours():
    with pytest.warns(UserWarning, match="no particles"):
        result = VelocityStructureFunction([0, 1])(_sample(2)[:0])
    np.testing.assert_array_equal(result["count"], [0])
    assert np.isnan(result["total"]).all()


@pytest.mark.parametrize("radius, expected", [(1e-200, 0), (1e200, 45)])
def test_extreme_search_radius_avoids_invalid_squared_support(radius, expected, monkeypatch):
    monkeypatch.setattr(KDTree, "pair_blocks", lambda *_a, **_kw: pytest.fail("unsafe squared support"))
    result = VelocityStructureFunction([0, radius])(_sample(10))
    np.testing.assert_array_equal(result["count"], [expected])
