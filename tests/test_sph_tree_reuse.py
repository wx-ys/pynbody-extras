"""Explicit KDTree smoothing borrows the tree without relabelling snapshot fields."""

from contextlib import nullcontext

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray
from pynbody.units import Unit

from pynbodyext.calculate.bins import prepare_sph
from pynbodyext.calculate.bins._sph.geometry import smooth_array


@pytest.fixture(autouse=True)
def repeatable_search(monkeypatch):
    monkeypatch.setitem(pynbody.config, "number_of_threads", 1)
    monkeypatch.setitem(pynbody.config["sph"], "smooth-particles", 16)


def gas_family(dtype=np.float64):
    sim = pynbody.new(gas=160, dm=96)
    # Recreate both arrays so pynbody.new's default precision does not prevail.
    del sim["pos"], sim["mass"]
    pos = np.random.default_rng(778).uniform(0, 10, (len(sim), 3))
    sim["pos"] = SimArray(pos.astype(dtype), "kpc")
    sim["mass"] = SimArray(np.ones(len(sim), dtype=dtype), "Msol")
    return sim.gas


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_cold_and_cached_tree_lengths_leave_supplied_h_and_subsequent_rho_unchanged(tmp_path, dtype):
    reference = gas_family(dtype)
    h = reference["smooth"]
    supplied = SimArray(np.asarray(h) * 0.9, "kpc")
    expected_rho = reference["rho"]
    for hit in (False, True):
        gas = gas_family(dtype)
        gas["smooth"] = supplied.copy()
        prepared = prepare_sph(gas, smooth="kdtree", cache=tmp_path)
        assert prepared.cache_hit is hit
        actual = prepared.resolve(gas, source="kdtree", target=Unit("pc"))
        np.testing.assert_array_equal(actual, h.in_units("pc"))
        np.testing.assert_array_equal(gas["smooth"], supplied)
        np.testing.assert_array_equal(gas["rho"], expected_rho)
        np.testing.assert_array_equal(gas["smooth"], supplied)


@pytest.mark.parametrize("interrupt", [False, True])
def test_borrowed_tree_retains_its_existing_smoothing_reference(monkeypatch, interrupt):
    gas = gas_family()
    h = gas["smooth"]
    tree = gas.kdtree
    original = tree.get_array_ref("smooth")
    assert original is not None
    if interrupt:

        def fail(*args):
            raise RuntimeError("interrupted search")

        monkeypatch.setattr(tree, "populate", fail)
        with pytest.raises(ValueError, match="interrupted search"):
            smooth_array(gas, source="kdtree")
    else:
        np.testing.assert_array_equal(smooth_array(gas, source="kdtree"), h)
    assert gas.kdtree is tree
    assert tree.get_array_ref("smooth") is original
    assert not gas.immediate_mode


@pytest.mark.parametrize("nested", [False, True])
def test_indexed_search_uses_only_selected_neighbours_and_preserves_outer_scope(nested):
    indices = np.arange(0, 160, 2)
    other = gas_family()
    with other.immediate_mode:
        expected = pynbody.sph.smooth(other[indices])

    gas = gas_family()
    selected = gas[indices]
    with gas.immediate_mode if nested else nullcontext():
        prepared = prepare_sph(selected, smooth="kdtree")
        assert bool(gas.immediate_mode) is nested
        assert "smooth" not in gas.keys()
        assert not hasattr(gas, "kdtree")
        again = gas[indices]
        assert again.kdtree is selected.kdtree
        np.testing.assert_array_equal(prepared.resolve(again, source="kdtree", target=None), expected)
    assert not gas.immediate_mode
    parent = gas["smooth"][indices]
    np.testing.assert_array_equal(smooth_array(selected, source="snapshot"), parent)
    assert not np.array_equal(parent, expected)
