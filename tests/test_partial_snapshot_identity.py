"""A partial file load can never read or replace a complete snapshot's measurements."""

from types import SimpleNamespace

import pynbody
import pytest
from test_database import write_snapshot

from pynbodyext import Database
from pynbodyext.calculate import (
    ConfiguredSnapshotIdentity,
    EvalEngine,
    LogicalSnapshotIdentity,
    SampleTable,
    id_based_sim_identity,
    snapshot_identity,
)
from pynbodyext.properties import ParamSum
from pynbodyext.sql import SQLAlchemyResultStore


def _partial(path):
    sim = pynbody.load(path, take=[0, 1])
    sim.physical_units()
    return sim


@pytest.mark.parametrize("full_first", [False, True])
def test_partial_and_full_do_not_share_persistent_results(tmp_path, full_first):
    full = write_snapshot(tmp_path / "snap")
    part = _partial(full.filename)
    calc = ParamSum("mass")
    path = tmp_path / "results.sqlite"
    with Database(path) as db:
        original = calc.run(full, database=db).store_ref if full_first else None
    store = SQLAlchemyResultStore(f"sqlite:///{path}")
    try:
        with pytest.warns(UserWarning, match="session-only"):
            partial = calc.run(part, store=store)
        assert partial.value.in_units("Msol") == 3 and not partial.from_store
        assert partial.store_ref is None
        assert partial.provenance.sim_signature == id_based_sim_identity(part)
        with pytest.warns(UserWarning, match="session-only"):
            calc.run(part, store=store, reuse=False)
        assert len(store.list_refs()) == int(full_first)
        result = calc.run(full, store=store)
        assert result.value.in_units("Msol") == 10 and result.from_store is full_first
        if original:
            assert result.store_ref == original
    finally:
        store.engine.dispose()
    with Database(path) as db:
        hit = calc.run(full, database=db)
        assert hit.from_store and hit.store_ref == result.store_ref and hit.value.in_units("Msol") == 10
        with pytest.raises(ValueError, match="stable"):
            calc.run(part, database=db)


@pytest.mark.parametrize("kind", ["path", "configured", "custom_path"])
def test_partial_views_have_distinct_session_addresses(tmp_path, kind):
    full = write_snapshot(tmp_path / "snap")
    part = _partial(full.filename)
    logical = LogicalSnapshotIdentity("p", "box", "99")
    provider = {
        "path": snapshot_identity,
        "configured": ConfiguredSnapshotIdentity({full.filename: logical}),
        "custom_path": lambda sim: ("sim", str(sim.ancestor.filename)),
    }[kind]
    store = SQLAlchemyResultStore(f"sqlite:///{tmp_path / 'results.sqlite'}")
    try:
        calc = ParamSum("mass")
        engine = EvalEngine(sim_identity=provider)
        for sim in (part, part[[1]]):
            if kind != "custom_path":
                assert provider(sim) == id_based_sim_identity(sim)
            assert engine.make_sim_signature(sim) == id_based_sim_identity(sim)
            with pytest.warns(UserWarning, match="session-only"):
                assert engine.run(calc, sim, store=store).store_ref is None
        with pytest.warns(UserWarning, match="session-only"):
            sample = SampleTable({"M": calc}, store=store, sim_identity=provider).compute([full, part])
        assert sample.column("M").tolist() == [10, 3]
        assert len(store.list_refs()) == 1 and not sample.rows[1].refs
    finally:
        store.engine.dispose()


@pytest.mark.parametrize("marker", ["incomplete_file_set", "_load_control"])
def test_other_known_partial_load_markers_apply_to_views(tmp_path, marker):
    sim = pynbody.new(dm=2)
    sim._filename = str(tmp_path / "snapshot")
    setattr(sim, marker, True if marker == "incomplete_file_set" else SimpleNamespace(_ids=[2, 3]))
    view = sim[[0]]
    assert snapshot_identity(sim) == id_based_sim_identity(sim)
    assert snapshot_identity(view) == id_based_sim_identity(view)


def test_explicit_logical_loader_preserves_partial_replay(tmp_path):
    full = write_snapshot(tmp_path / "snap")
    part = _partial(full.filename)
    logical = LogicalSnapshotIdentity("p", "box", "99", loader_id="first-two")
    provider = ConfiguredSnapshotIdentity({full.filename: logical})
    assert provider(part) == logical.signature()
    assert provider(part[[1]])[:-1] == (*logical.signature(), "subset", None)
    path = tmp_path / "results.sqlite"
    calc = ParamSum("mass")
    store = SQLAlchemyResultStore(f"sqlite:///{path}")
    try:
        first = calc.run(part, store=store, sim_identity=provider)
        assert first.store_ref.sim_signature == logical.signature()
        assert calc.run(full, store=store).value.in_units("Msol") == 10
    finally:
        store.engine.dispose()
    with Database(path, project="p") as db:
        db.bind_loader("first-two", _partial)
        obj = db.register(part, simulation="box", snapshot="99", loader="first-two")
        assert calc.run(obj).store_ref == first.store_ref
        assert calc.run(obj, mode="refresh").value.in_units("Msol") == 3


def test_recycled_view_address_cannot_reuse_another_partial_selection(monkeypatch):
    from pynbodyext.calculate import InMemoryResultStore
    from pynbodyext.calculate.runtime import sim_identity

    sim = pynbody.new(star=2)
    sim["mass"][:] = [2, 9]
    sim.partial_load = True
    store = InMemoryResultStore()
    calc = ParamSum("mass")
    # Model two short-lived views receiving the same Python address.
    monkeypatch.setattr(sim_identity, "id", lambda obj: 42, raising=False)
    for i, expected in enumerate([2, 9]):
        view = sim[[i]]
        assert calc.run(view, store=store).value == expected
        assert calc.run(view, store=store).from_store
        del view


@pytest.mark.parametrize("entry", ["engine", "sample"])
def test_one_identity_for_store_execution_and_selection_history(entry):
    from pynbodyext.calculate import InMemoryResultStore

    sim = pynbody.new(star=2)
    sim["mass"][:] = [2, 9]
    calls = []

    def revision(obj):
        assert obj is sim
        calls.append(obj)
        return ("sim", "revision", len(calls))

    store = InMemoryResultStore()
    if entry == "engine":
        result = EvalEngine(sim_identity=revision).run(ParamSum("mass"), sim, store=store)
        assert result.provenance.sim_signature == ("sim", "revision", 1)
    else:
        table = SampleTable({"mass": ParamSum("mass"), "other": ParamSum("mass")}, store=store, sim_identity=revision)
        row = table.add(sim)
        assert {ref.sim_signature for ref in row.refs.values()} == {row.identity}
    assert len(calls) == 1
