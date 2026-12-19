"""Population-level sampling preserves the objects behind each measurement."""

import numpy as np
import pytest
from pynbody.array import SimArray
from pynbody.halo.number_array import HaloNumberCatalogue
from test_database import write_snapshot

from pynbodyext import Database, StudyTable
from pynbodyext.properties import ParamSum
from pynbodyext.properties.matching import match_controls, stratified_sample


def test_draws_include_final_edge_exclude_missing_and_restore_population():
    mass = np.ma.array([8, 8.5, 8.8, 9, 10, 11, 12, 14, np.nan, 9], mask=[False] * 9 + [True])
    edges = [8, 9, 10, 10.5, 11, 12]
    ids = [2**63 + i for i in range(len(mass))]
    result = stratified_sample(mass, edges, per_bin=2, seed=31, ids=ids)
    np.testing.assert_array_equal(result.population, [3, 1, 1, 0, 2])
    np.testing.assert_array_equal(result.selected, [2, 1, 1, 0, 2])
    assert result.seed == 31
    assert result.ids == tuple(ids[i] for i in result.indices)
    np.testing.assert_equal(result.indices, stratified_sample(mass, edges, per_bin=2, seed=31).indices)
    assert len(np.unique(result.indices)) == len(result.indices)
    np.testing.assert_allclose(result.probability, [2 / 3, 2 / 3, 1, 1, 1, 1])
    np.testing.assert_allclose(result.weights.sum(), 7)
    assert all(i in result.indices for i in (3, 4, 5, 6))


def test_draws_resolve_simarray_edges_and_keep_empty_bins():
    result = stratified_sample(SimArray([100.0, 1000.0, 1200.0], "pc"), SimArray([0, 1, 2], "kpc"), per_bin=1)
    np.testing.assert_array_equal(result.population, [1, 2])
    none = stratified_sample([np.nan], [0, 1, 2], per_bin=3)
    np.testing.assert_array_equal(none.selected, [0, 0])
    assert none.indices.dtype == np.intp and none.ids == ()


def test_scaled_distances_exact_categories_limits_and_identity():
    data = {
        "M": SimArray([10.0, 11.0, 9.0, 9.5, 11.0, 10.0], "Msol"),
        "z": [4, 7, 3, 4, 4, 4],
        "group": ["a", "a", "a", "a", "b", "a"],
        "sfr": [0, 1, 2, 3, 1, 0],
    }
    ids = [(7, key) for key in [1, "1", 2, 3, 4, 5]]
    matches = match_controls(
        data,
        [0],
        np.ones(6, bool),
        scales={"M": "0.25 Msol", "z": 1},
        exact=["group"],
        calipers={"M": "1 Msol"},
        limits={"sfr": (1, 2)},
        ids=ids,
        count=3,
    )
    assert [p.control for p in matches] == [ids[2], ids[1], None]
    assert [p.rank for p in matches] == [1, 2, 3]
    assert matches[0].target == ids[0]
    assert matches[0].offsets == {"M": -1.0, "z": -1.0}
    assert matches[0].distance == pytest.approx(np.sqrt(17))
    assert matches[1].distance == pytest.approx(5)
    assert [p.weight for p in matches] == [0.5, 0.5, 0.0]
    assert matches[2].reason == "insufficient_controls" and matches[2].distance is None


def test_self_exclusion_ties_masks_reuse_and_random_seed():
    data = {"z": np.ma.array([1.0, 1.0, 1.0, 1.0, 1.0], mask=[0, 0, 0, 0, 1]), "host": [1, 1, 1, 1, 1]}
    kwargs = {"scales": {"z": 1}, "exact": ["host"]}
    targets = [1, 0, 4]
    matches = match_controls(data, targets, [3, 2, 4], **kwargs)
    assert [m.control for m in matches] == [2, 2, None] and matches[-1].reason == "missing_target"
    distinct = match_controls(data, targets, [3, 2, 4], reuse=False, **kwargs)
    assert [m.control for m in distinct] == [2, 3, None]
    assert match_controls(data, [0], [0, 4], **kwargs)[0].reason == "no_control"
    assert match_controls(data, [0], [], **kwargs)[0].control is None
    a = match_controls(data, [0], [0, 1, 2, 3], method="random", seed=13, count=3, **kwargs)
    assert a == match_controls(data, [0], [3, 2, 1, 0], method="random", seed=13, count=3, **kwargs)
    assert sorted(p.control for p in a) == [1, 2, 3]


def test_large_offsets_categorical_ids_and_missing_calipers():
    data = {
        "x": np.array([1e160, 0.0, 1.5e160, 1e160]),
        "c": np.array([2**63, 2**63, 2**63, 2**63 + 1], dtype=np.uint64),
    }
    (m,) = match_controls(data, [0], [1, 2, 3], scales={"x": 1.0}, exact=["c"])
    assert m.control == 2 and m.distance == pytest.approx(5e159)
    (missing,) = match_controls(data, [0], [1, 2], scales={"x": 1.0}, calipers={"x": 1e150})
    assert missing.reason == "no_control"


def test_detached_study_uses_objects_and_retains_missing_rows(tmp_path):
    sim = write_snapshot(tmp_path / "snap")
    with Database(tmp_path / "study.sqlite") as db:
        source = db.register(sim, simulation="s", snapshot="0")
        sim["grp"] = np.zeros(4, dtype=int)
        cat = db.register_catalogue(source, HaloNumberCatalogue(sim, array="grp"), name="groups")
        objects = [cat.halos[0].subhalos.register(i, particles=sim[:i]) for i in range(1, 4)]
        mass = ParamSum("mass")
        for obj in objects[:2]:
            mass.run(obj)
        table = db.study(objects=objects, calculations={"M": mass}).collect(missing="keep")
        table.save(tmp_path / "sample.json")
    loaded = StudyTable.load(tmp_path / "sample.json")
    pair, miss = match_controls(loaded, [0, 2], [1, 2], scales={"M": "2 Msol"})
    assert pair.distance == pytest.approx(1)
    assert (pair.target, pair.control) == loaded.objects[:2]
    assert miss.target == loaded.objects[2] and miss.reason == "missing_target"


@pytest.mark.parametrize(
    "args",
    [
        {"targets": [-1]},
        {"controls": [1, 1]},
        {"ids": [1, 1]},
        {"scales": {"x": 0}},
        {"scales": {"x": np.inf}},
        {"limits": {"x": (2, 1)}},
        {"count": True},
        {"seed": -1},
        {"calipers": {"x": -1}},
        {"method": "other"},
        {"exact": "x"},
        {"reuse": 1},
        {"controls": np.ma.array([1], mask=[True])},
        {"scales": {"x": "1 kpc"}},
        {"targets": [True]},
    ],
)
def test_matching_validation(args):
    opts = {"targets": [0], "controls": [1], "scales": {"x": 1}}
    with pytest.raises(ValueError):
        match_controls({"x": [2, 1]}, **(opts | args))


@pytest.mark.parametrize("edges", [[0, 1, 1], [0, 2, np.nan], [1], [0, np.inf], [[1, 2]]])
def test_invalid_sampling(edges):
    with pytest.raises(ValueError):
        stratified_sample([1, 2], edges, per_bin=2)
