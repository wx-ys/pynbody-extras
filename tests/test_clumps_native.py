"""Closed-distance particle connectivity using the spatial order of a pynbody tree."""

import numpy as np
import pynbody
import pytest
from native_helpers import require_native
from pynbody.array import SimArray
from pynbody.kdtree import KDTree

from pynbodyext.extensions.properties import clumps


@pytest.fixture
def native():
    require_native()
    from pynbodyext import _native

    return _native.clump_groups


@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("minimum", [1, 3])
def test_hierarchy_matches_scipy_and_borrows_private_tree_order(native, monkeypatch, periodic, minimum):
    rng = np.random.default_rng(234)
    sim = pynbody.new(gas=521)
    sim["pos"] = SimArray(rng.random((len(sim), 3)), "kpc")
    sim["pos"][::13] = sim["pos"][3]
    sim["mass"] = SimArray(rng.lognormal(sigma=10, size=len(sim)), "Msol")
    sim["rho"] = SimArray(rng.integers(1, 5, size=len(sim)), "Msol kpc^-3")
    sim["smooth"] = SimArray(np.full(len(sim), 0.22), "kpc")
    sim.build_tree()
    original_tree, original_pos = sim.kdtree, np.array(sim["pos"])
    calls, orders = [], []
    serialize = KDTree.serialize

    def track(tree):
        state = serialize(tree)
        orders.append(state[3])
        return state

    def checked(xyz, order, *args):
        if not periodic:
            assert np.shares_memory(xyz, np.asarray(sim["pos"]))
        assert np.shares_memory(order, orders[0])
        result = native(xyz, order, *args)
        assert result is not None
        calls.append(result)
        return result

    monkeypatch.setattr(KDTree, "serialize", track)
    monkeypatch.setattr(clumps, "_native_groups", lambda: checked)
    calc = clumps.ParticleClumps(
        0.109, density_thresholds=(1, 2, 3, 4), min_particles=minimum, box_size=1.0 if periodic else None
    )
    actual = calc(sim)
    assert len(orders) == 1 and len(calls) == 4
    assert sim.kdtree is original_tree
    np.testing.assert_array_equal(sim["pos"], original_pos)
    np.testing.assert_array_equal(sim["smooth"], 0.22)
    monkeypatch.setattr(clumps, "_native_groups", lambda: None)
    reference = calc(sim)
    for key in reference:
        if key == "mass":
            assert actual[key].units == reference[key].units
            np.testing.assert_allclose(actual[key], reference[key], rtol=2e-14)
        else:
            np.testing.assert_array_equal(actual[key], reference[key], err_msg=key)


def test_consecutive_groups_include_coincident_and_wrapped_positions(native):
    data = np.zeros((160, 6))
    xyz = data[::-2, ::2]
    xyz[:, 0] = np.arange(len(xyz)) % 3
    xyz[2::3, 0] = 3.94
    order = np.arange(len(xyz), dtype=np.intp)[::-1]
    active = np.ones(len(data), dtype=bool)[::2]
    active[0] = False
    data.flags.writeable = order.flags.writeable = xyz.flags.writeable = active.flags.writeable = False
    members, offsets = native(xyz, order, active, 4.0, 0.1, 1)
    expected1 = np.flatnonzero(xyz[:, 0] == 1)
    expected2 = np.flatnonzero((xyz[:, 0] != 1) & active)
    np.testing.assert_array_equal(offsets, [0, len(expected1), len(xyz) - 1])
    np.testing.assert_array_equal(np.sort(members[: offsets[1]]), expected1)
    np.testing.assert_array_equal(np.sort(members[offsets[1] :]), expected2)


@pytest.mark.parametrize("radius", [np.nextafter(1.0, 0), 1.0, np.nextafter(1.0, 2)])
def test_ambiguous_link_replays_the_original_distance_test(native, radius):
    sim = pynbody.new(gas=3)
    sim["pos"] = SimArray([[0.0, 0, 0], [1.0, 0, 0], [0.0, 0, 0]], "kpc")
    sim["mass"] = SimArray(np.ones(3), "Msol")
    assert native(np.asarray(sim["pos"]), np.arange(3, dtype=np.intp), None, None, radius, 1) is None
    groups = clumps.ParticleClumps(radius, min_particles=1)(sim)
    np.testing.assert_array_equal(groups["labels"], [[1, 1 if radius >= 1 else 2, 1]])


def test_native_checks_shapes_permutation_and_overflow(native):
    pos, order = np.zeros((3, 3)), np.arange(3, dtype=np.intp)
    for bad_order in (order[:1], order + 1, order - 1, order * 0):
        with pytest.raises(ValueError):
            native(pos, bad_order, None, None, 1.0, 1)
    with pytest.raises(ValueError):
        native(pos, order, np.ones(2, dtype=bool), None, 1.0, 1)
    with pytest.raises(ValueError):
        native(pos[:, :2], order, None, None, 1.0, 1)
    with pytest.raises(ValueError):
        native(pos, order, None, None, 1.0, 0)
    assert native(pos, order, None, None, 1e-200, 1) is None
    assert native(pos, order, None, None, 1e200, 1) is None


def test_ordered_binding_inputs_and_missing_tree_permutation(monkeypatch, native):
    rng = np.random.default_rng(728)
    sim = pynbody.new(gas=68)
    sim["pos"] = SimArray(rng.normal(size=(len(sim), 3)) * 0.3, "kpc")
    sim["vel"] = SimArray(rng.normal(size=(len(sim), 3)) * 3, "km s^-1")
    sim["mass"] = SimArray(rng.uniform(size=len(sim)) * 1e8, "Msol")
    sim["rho"] = SimArray(rng.random(len(sim)), "Msol kpc^-3")
    calc = clumps.ParticleClumps(0.259, binding=True, softening="10 pc", density_thresholds=[0.0, 0.6])
    actual = calc(sim)
    assert len(actual["is_bound"])
    monkeypatch.delattr(KDTree, "serialize")
    reference = calc(sim)
    for key, value in reference.items():
        if key == "mass":
            np.testing.assert_allclose(actual[key], value, rtol=2e-14)
        else:
            np.testing.assert_array_equal(actual[key], value, err_msg=key)
