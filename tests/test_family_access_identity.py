"""Reusable particle views require the same rows and the same field access."""

import numpy as np
import pynbody
import pytest
from sqlalchemy import select
from test_particle_cache_gadget import write_gadget

from pynbodyext import Database
from pynbodyext.calculate import (
    ConfiguredSnapshotIdentity,
    ErrorPolicy,
    FilterBase,
    FilterResult,
    LogicalSnapshotIdentity,
    Pipeline,
    SampleTable,
    id_based_sim_identity,
    snapshot_identity,
)
from pynbodyext.calculate.runtime.persistence import capture_input
from pynbodyext.orm import Selection
from pynbodyext.orm.selections import materialize_indices
from pynbodyext.properties import ParamSum
from pynbodyext.sql import SQLAlchemyResultStore


@pytest.fixture
def path(tmp_path):
    filename = tmp_path / "snapshot_099.hdf5"
    write_gadget(filename, many_dm=True)
    return str(filename)


@pytest.mark.parametrize("family_first", [True, False])
def test_cold_family_and_generic_views_never_reuse_each_others_density(path, family_first):
    def fresh(family):
        root = pynbody.load(path)
        return root.gas if family else root[np.arange(4)]

    calc = ParamSum("rho")
    expected = {family: calc.run(fresh(family)).value for family in (True, False)}
    assert expected[True] == pytest.approx(2.0)
    assert expected[False] != pytest.approx(expected[True])
    store = SQLAlchemyResultStore("sqlite://")
    try:
        # A historical address lacks the information needed to select either mode.
        signature = snapshot_identity(fresh(True))
        legacy = (*signature[:-2], signature[-1])
        old = calc.run(fresh(True), store=store, sim_identity=lambda _: legacy)
        for family in (family_first, not family_first):
            saved = calc.run(fresh(family), store=store)
            assert not saved.from_store
            assert saved.value == pytest.approx(expected[family])
            hit = calc.run(fresh(family), store=store)
            assert hit.from_store and hit.store_ref == saved.store_ref
            assert hit.value == pytest.approx(expected[family])
            refreshed = calc.run(fresh(family), store=store, reuse=False)
            assert refreshed.store_ref != hit.store_ref
            assert refreshed.value == pytest.approx(expected[family])
        assert len(store.list_refs()) == 3
        assert store.fetch(old.store_ref).value == pytest.approx(2.0)
    finally:
        store.engine.dispose()


def test_family_replay_preserves_duplicates_and_field_access_across_reopen(path, tmp_path):
    target = tmp_path / "analysis.sqlite"
    indices = [3, 0, 3]
    calc = ParamSum("rho")
    with Database(target) as db:
        family = calc.run(pynbody.load(path).gas[indices], database=db)
        generic = calc.run(pynbody.load(path)[indices], database=db)
        assert family.value == pytest.approx(1.8)
        assert not generic.from_store and generic.value != pytest.approx(family.value)
        assert family.store_ref.sim_signature != generic.store_ref.sim_signature
        assert family.store_ref.sim_signature[-1] == generic.store_ref.sim_signature[-1]
    with Database(target) as db, db.particle_cache():
        for result in (family, generic):
            ref = result.store_ref
            loaded = db._registered_input(ref.sim_signature).load()
            assert snapshot_identity(loaded) == ref.sim_signature
            np.testing.assert_array_equal(loaded.get_index_list(loaded.ancestor), indices)
            hit = calc.run(loaded, database=db)
            assert hit.from_store and hit.store_ref == ref
            assert calc.run(loaded).value == pytest.approx(result.value)


def test_family_constraint_is_checked_against_the_root_not_inferred_from_row_numbers(path):
    root = pynbody.load(path)
    with pytest.raises(ValueError, match="family"):
        materialize_indices(root, [0, 4], family="gas")
    halo = root.gas[[0, 2]]
    halo._halo_number = 0
    assert snapshot_identity(halo) == id_based_sim_identity(halo)


def test_legacy_subset_is_inspectable_but_cannot_choose_a_replay_mode(path, tmp_path):
    root = pynbody.load(path)
    calc = ParamSum("rho")

    def legacy(sim):
        signature = snapshot_identity(sim)
        return signature if sim is root else (*signature[:-2], signature[-1])

    target = tmp_path / "history.sqlite"
    with Database(target) as db:
        old = calc.run(root.gas, sim_identity=legacy).save(db)
    with Database(target) as db:
        assert db.fetch(old).value == pytest.approx(2.0)
        source = db._registered_input(old.sim_signature)
        with db._repo.session() as session:
            selection = session.scalar(select(Selection.id).where(Selection.view_input_id == source.input_id))
        assert db._repo.get_selection(selection).view_input.signature == old.sim_signature
        for replay in (source.load, lambda: calc.run(source), lambda: db._repo.load_selection(selection)):
            with pytest.raises(ValueError, match="legacy subset"):
                replay()
        # Fresh measurements can coexist with the historical particle-index descriptor.
        fresh = calc.run(pynbody.load(path)[np.arange(4)], database=db)
        assert not fresh.from_store and fresh.value != pytest.approx(2.0)
        assert db.fetch(old).value == pytest.approx(2.0)


_MASK = np.array([False, False, True, True])
_MASK.flags.writeable = False


@FilterBase.dataclass
class SameMask(FilterBase):
    family_specific: bool

    def calculate(self, sim, params=None):
        return FilterResult(_MASK, sim, family=pynbody.family.star if self.family_specific else None)


@pytest.mark.parametrize("cache", [False, True])
@pytest.mark.parametrize("family_first", [False, True])
def test_identical_read_only_mask_cannot_hide_a_missing_global_field(cache, family_first):
    sim = pynbody.new(gas=2, star=2, order="gas,star")
    sim.star["luminosity"] = [2.0, 3.0]
    total = 2 * ParamSum("luminosity")
    outputs = {"family" if f else "global": total.filter(SameMask(f)) for f in (family_first, not family_first)}
    result = Pipeline(outputs).run(sim, errors=ErrorPolicy.COLLECT_PARTIAL, cache=cache)
    assert not result.ok and result.value["family"] == 10 and result.value["global"] is None
    assert any("luminosity" in item.run.error.message for item in result.find("errors"))


def test_unverified_copies_do_not_inherit_a_file_location_or_each_others_sample_row(tmp_path):
    calc = ParamSum("mass")
    table = SampleTable({"mass": calc})
    store = SQLAlchemyResultStore("sqlite://")
    try:
        for masses in ([1, 2], [7, 11]):
            root = pynbody.new(2)
            root["mass"] = masses
            copy = root.get_copy_on_access_simsnap()
            assert snapshot_identity(copy) == id_based_sim_identity(copy)
            assert capture_input(copy).location is None
            with pytest.warns(UserWarning, match="session-only"):
                result = calc.run(copy, store=store)
            assert result.value == sum(masses) and result.store_ref is None
            table.add(copy)
        assert [row["mass"] for row in table] == [3, 18]
        assert not store.list_refs()
    finally:
        store.engine.dispose()

    # A copy may also present the same filename as a real configured input.
    path = str(tmp_path / "source")
    root._filename = path
    provider = ConfiguredSnapshotIdentity({path: LogicalSnapshotIdentity("project", "sim", "snap")})
    copy = root.get_copy_on_access_simsnap()
    copy._filename = path
    assert provider(copy) == id_based_sim_identity(copy) != provider(root)
    assert capture_input(copy, provider).location is None


def test_native_file_copies_made_in_different_frames_stay_local_after_revert(path):
    root = pynbody.load(path)
    # Some readers retain a Path. Pynbody's native copy appends its suffix with string addition.
    root._filename = str(root.filename)
    original = root.get_copy_on_access_simsnap()
    before = original["x"].copy()
    with root.translate([1.0, 0.0, 0.0]):
        shifted = root.get_copy_on_access_simsnap()
        np.testing.assert_allclose(shifted["x"], before + 1)
    assert original.filename == shifted.filename
    assert snapshot_identity(original) != snapshot_identity(shifted)
    assert snapshot_identity(root) == ("sim", path)
    for fork in (original, shifted):
        assert snapshot_identity(fork) == id_based_sim_identity(fork)
        assert capture_input(fork).location is None
