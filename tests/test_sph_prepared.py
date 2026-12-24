"""Smoothing lengths are valid only for their original numerical inputs."""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray
from pynbody.kdtree import KDTree
from pynbody.units import Unit

from pynbodyext.calculate.bins._sph.geometry import smooth_array
from pynbodyext.calculate.bins.prepared import prepare_sph


@pytest.fixture
def repeatable_tree(monkeypatch):
    # This tiny periodic sample has radii close to half the box size.
    # Independent multi-threaded pynbody 2.8 searches on it can return different h.
    monkeypatch.setitem(pynbody.config, "number_of_threads", 1)


def snapshot(family="gas", *, supplied=False):
    n = 96
    sim = pynbody.new(**{family: n})
    sim["pos"] = SimArray(np.random.default_rng(37).uniform(0, 8, (n, 3)), "kpc")
    sim["mass"] = SimArray(np.linspace(1, 2, n), "Msol")
    sim["iord"] = np.arange(n)
    sim.properties["boxsize"] = SimArray(8.0, "kpc")
    if supplied:
        sim["smooth"] = SimArray(np.linspace(1, 10, n, dtype=np.float32), "pc")
    return sim


@pytest.mark.parametrize("source", ["snapshot", "kdtree"])
@pytest.mark.parametrize("family_view", [False, True])
@pytest.mark.usefixtures("repeatable_tree")
def test_disk_hit_on_new_snapshot_skips_neighbour_search(tmp_path, monkeypatch, source, family_view):
    def particles():
        s = snapshot()
        return s.gas if family_view else s

    sim = particles()
    prepared = prepare_sph(sim, smooth=source, cache=tmp_path)
    assert not prepared.cache_hit
    expected = smooth_array(sim, source=source, target=Unit("pc"))
    np.testing.assert_array_equal(prepared.resolve(sim, source=source, target=Unit("pc")), expected)

    def unexpected(*args, **kwargs):
        pytest.fail("a valid cache hit must skip the neighbour search")

    monkeypatch.setattr(KDTree, "populate", unexpected)
    assert prepare_sph(sim, smooth=source, cache=tmp_path).cache_hit
    other = particles()
    again = prepare_sph(other, smooth=source, cache=tmp_path)
    assert again.cache_hit
    np.testing.assert_array_equal(again.resolve(other, source=source, target=Unit("pc")), expected)
    assert "smooth" not in other.keys()


def test_snapshot_field_is_authoritative_and_keeps_native_rounding(tmp_path):
    sim = snapshot(supplied=True)
    before = sim["smooth"].copy()
    first = prepare_sph(sim, cache=tmp_path)
    second = prepare_sph(sim, cache=tmp_path)
    assert first.smooth == "snapshot"
    assert not first.cache_hit and second.cache_hit
    for unit in ["pc", "kpc", "Mpc"]:
        expected = smooth_array(sim, source="snapshot", target=Unit(unit))
        np.testing.assert_array_equal(second.resolve(sim, source="snapshot", target=Unit(unit)), expected)
    np.testing.assert_array_equal(sim["smooth"], before)
    sim["smooth"][2] += 1
    with pytest.raises(ValueError, match="match"):
        first.resolve(sim, source="snapshot", target=Unit("pc"))
    changed = prepare_sph(sim, cache=tmp_path)
    assert not changed.cache_hit
    np.testing.assert_array_equal(changed.resolve(sim, source="snapshot", target=Unit("pc")), sim["smooth"])
    # Never seed a missing snapshot field with another snapshot's supplied h.
    assert not prepare_sph(snapshot(), cache=tmp_path).cache_hit


def test_cache_replays_the_exact_lengths_from_one_search(tmp_path):
    sim = snapshot()
    before = prepare_sph(sim, cache=tmp_path)
    fresh = snapshot()
    hit = prepare_sph(fresh, cache=tmp_path)
    assert hit.cache_hit
    np.testing.assert_array_equal(
        hit.resolve(fresh, source="snapshot", target=None), before.resolve(sim, source="snapshot", target=None)
    )


@pytest.mark.usefixtures("repeatable_tree")
def test_kdtree_ignores_supplied_smoothing_lengths(tmp_path):
    sim = snapshot(supplied=True)
    expected = smooth_array(sim, source="kdtree")
    prepared = prepare_sph(sim, smooth="kdtree", cache=tmp_path)
    sim["smooth"][:] = 500.0
    np.testing.assert_array_equal(prepared.resolve(sim, source="kdtree", target=Unit("kpc")), expected)
    with pytest.raises(ValueError, match="match"):
        prepared.resolve(sim, source="snapshot", target=Unit("kpc"))
    assert not prepare_sph(sim, smooth="snapshot", cache=tmp_path).cache_hit


def test_snapshot_subset_uses_parent_neighbours(tmp_path):
    sim = snapshot()
    first = prepare_sph(sim.gas[:8], cache=tmp_path)
    expected = smooth_array(sim.gas, source="snapshot")[:8]
    np.testing.assert_array_equal(first.resolve(sim.gas[:8], source="snapshot", target=Unit("kpc")), expected)
    # The selected particles are identical, while all their neighbours changed.
    other = snapshot()
    other["pos"][8:] = (other["pos"][8:] + 2.0) % 8.0
    again = prepare_sph(other.gas[:8], cache=tmp_path)
    assert not again.cache_hit
    result = again.resolve(other.gas[:8], source="snapshot", target=Unit("kpc"))
    np.testing.assert_array_equal(result, smooth_array(other.gas, source="snapshot")[:8])
    assert not np.array_equal(result, expected)


@pytest.mark.parametrize("change", ["pos", "mass", "iord", "family", "units", "box", "config", "context", "order"])
def test_identity_tracks_solver_inputs(tmp_path, monkeypatch, change):
    sim = snapshot(supplied=True)
    prepared = prepare_sph(sim, cache=tmp_path)
    other = snapshot("dm" if change == "family" else "gas", supplied=True)
    if change in ("pos", "mass", "iord"):
        other[change][1] += 1
    elif change == "units":
        other["pos"].units = "1.0000001 kpc"
    elif change == "box":
        other.properties["boxsize"] = SimArray(8.001, "kpc")
    elif change == "config":
        monkeypatch.setitem(pynbody.config["sph"], "smooth-particles", 17)
    elif change == "context":
        other.properties["a"] = 0.5
    elif change == "order":
        other = other[np.arange(len(other))[::-1]]
    with pytest.raises(ValueError, match="match"):
        prepared.resolve(other, source="snapshot", target=Unit("kpc"))
    assert not prepare_sph(other, cache=tmp_path).cache_hit


@pytest.mark.parametrize("mode", ["truncated", "tampered", "misplaced"])
@pytest.mark.usefixtures("repeatable_tree")
def test_invalid_disk_record_is_recomputed_and_replaced(tmp_path, mode):
    sim = snapshot()
    first = prepare_sph(sim, cache=tmp_path)
    expected = first.resolve(sim, source="snapshot", target=Unit("kpc"))
    (record,) = tmp_path.iterdir()
    if mode == "truncated":
        record.write_bytes(record.read_bytes()[:12])
    elif mode == "tampered":
        raw = bytearray(record.read_bytes())
        raw[len(raw) // 2] ^= 1
        record.write_bytes(raw)
    else:
        changed = snapshot()
        changed["pos"][1] += 1
        prepare_sph(changed, cache=tmp_path / "other")
        (second,) = (tmp_path / "other").iterdir()
        record.write_bytes(second.read_bytes())
    fresh = snapshot()
    repaired = prepare_sph(fresh, cache=tmp_path)
    assert not repaired.cache_hit
    np.testing.assert_array_equal(repaired.resolve(fresh, source="snapshot", target=Unit("kpc")), expected)
    assert prepare_sph(snapshot(), cache=tmp_path).cache_hit


@pytest.mark.parametrize("cache", [None, "memory"])
def test_memory_preparation_is_detached_and_hashable(cache):
    sim = snapshot(supplied=True)
    prepared = prepare_sph(sim, cache=cache)
    assert not prepared.cache_hit
    assert {prepared: 1}[prepared] == 1
    with pytest.raises(FrozenInstanceError):
        prepared.smooth = "other"
    result = prepared.resolve(sim, source="snapshot", target=Unit("pc"))
    assert not np.shares_memory(result, sim["smooth"])
    assert not result.flags.writeable
    with pytest.raises(ValueError):
        result[1] = 12


def test_invalid_lengths_or_source_leave_no_cache(tmp_path):
    sim = snapshot(supplied=True)
    with pytest.raises(ValueError, match="smooth"):
        prepare_sph(sim, smooth="unknown", cache=tmp_path)
    sim["smooth"][0] = 0
    with pytest.raises(ValueError, match="positive"):
        prepare_sph(sim, cache=tmp_path)
    assert not list(tmp_path.iterdir())


def test_each_family_can_skip_its_own_search_on_reload(tmp_path, monkeypatch):
    def mixed():
        s = pynbody.new(dm=96, gas=96)
        s["pos"] = SimArray(np.random.default_rng(90).normal(size=(len(s), 3)), "kpc")
        s["mass"] = SimArray(np.ones(len(s)), "Msol")
        return s

    first = mixed()
    dm = prepare_sph(first.dm, cache=tmp_path)
    gas = prepare_sph(first.gas, cache=tmp_path)
    fresh = mixed()
    monkeypatch.setattr(KDTree, "populate", lambda *a: pytest.fail("unexpected search"))
    for sample, reference in [(fresh.dm, dm), (fresh.gas, gas)]:
        hit = prepare_sph(sample, cache=tmp_path)
        assert hit.cache_hit
        np.testing.assert_array_equal(
            hit.resolve(sample, source="snapshot", target=None),
            reference.resolve(sample, source="snapshot", target=None),
        )
    supplied = mixed()
    supplied.gas["smooth"] = SimArray(np.ones(len(supplied.gas)), "kpc")
    assert prepare_sph(supplied.dm, cache=tmp_path).cache_hit
    with pytest.raises(ValueError, match="smoothing length for every particle"):
        prepare_sph(supplied, cache=tmp_path)


def test_prebuilt_tree_with_stale_period_cannot_seed_cache(tmp_path):
    sim = snapshot()
    sim.build_tree()
    sim.properties["boxsize"] = SimArray(10.0, "kpc")
    with pytest.raises(ValueError, match="boxsize"):
        prepare_sph(sim, smooth="kdtree", cache=tmp_path)
    assert not list(tmp_path.glob("*.sph"))


def test_explicit_tree_thread_count_changes_identity(tmp_path, monkeypatch):
    monkeypatch.setitem(pynbody.config, "number_of_threads", 4)
    sim = snapshot()
    sim.build_tree(num_threads=1)
    prepare_sph(sim, smooth="kdtree", cache=tmp_path)
    assert not prepare_sph(snapshot(), smooth="kdtree", cache=tmp_path).cache_hit


def test_interrupted_publication_leaves_no_partial_record(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise OSError("interrupted")

    monkeypatch.setattr(type(tmp_path), "replace", fail)
    with pytest.raises(OSError, match="interrupted"):
        prepare_sph(snapshot(), cache=tmp_path)
    assert not list(tmp_path.iterdir())
