"""Exact input replay reads and verifies the referenced index block once."""

import json
from dataclasses import replace

import pytest
from sqlalchemy import event
from test_database import write_snapshot

import pynbodyext as pe
from pynbodyext.calculate.runtime.logical_identity import ConfiguredSnapshotIdentity, LogicalSnapshotIdentity
from pynbodyext.calculate.runtime.persistence import capture_input
from pynbodyext.calculate.runtime.sim_identity import snapshot_identity
from pynbodyext.database.database import encode_input
from pynbodyext.database.models import InputInfo
from pynbodyext.orm.models import DataObject, Selection
from pynbodyext.orm.selections import SelectionSpec, descriptor_key
from pynbodyext.properties import ParamSum


@pytest.fixture
def view(tmp_path):
    sim = write_snapshot(tmp_path / "snapshot")
    desc = capture_input(sim[[2, 0, 2]])
    with pe.Database(tmp_path / "db") as db:
        yield db, db._record_input(desc).id, desc


@pytest.mark.parametrize("logical", [False, True])
@pytest.mark.parametrize("kind", ["snapshot", "selection"])
def test_description_reads_hierarchy_without_extra_relationship_queries(tmp_path, logical, kind):
    sim = write_snapshot(tmp_path / "snapshot")
    with pe.Database(tmp_path / "db") as db:
        identity = LogicalSnapshotIdentity(db.project, "sim", "099")
        provider = ConfiguredSnapshotIdentity({sim.filename: identity}) if logical else snapshot_identity
        desc = capture_input(sim if kind == "snapshot" else sim[[2, 0, 2]], provider)
        input_id = db._record_input(desc).id
        reads = []
        with db._repo.session() as session:

            @event.listens_for(session, "do_orm_execute")
            def observe(state):
                if state.is_relationship_load:
                    reads.append(str(state.loader_strategy_path))

            assert db._description_in(session, input_id) == desc
        assert not reads


def test_description_checks_replay_before_hierarchy_in_callers_transaction(view):
    db, input_id, desc = view
    with db._repo.session() as session:
        info = session.get(InputInfo, input_id)
        original = info.description
        info.description = json.dumps({**json.loads(original), "indices_selection_id": 99999})
        session.get(DataObject, input_id).kind = "snapshot"
        session.flush()
        with pytest.raises(ValueError, match="missing particle selection index block"):
            db._description_in(session, input_id)
        info.description = original
        with pytest.raises(ValueError, match="stored input hierarchy conflicts"):
            db._description_in(session, input_id)
    # Closing the caller's session rolls back both changes.
    assert db._description(input_id) == desc


def test_inline_indices_cannot_substitute_for_a_selection_reference(view):
    db, input_id, desc = view
    with db._repo.session() as session, session.begin():
        info = session.get(InputInfo, input_id)
        payload = json.loads(info.description)
        del payload["indices_selection_id"]
        payload["indices"] = desc.indices
        info.description = json.dumps(payload)
    with pytest.raises(ValueError, match="selection"):
        db._description(input_id)
    with pytest.raises(ValueError, match="selection"):
        db._record_input(desc)
    with pytest.raises(ValueError, match="selection"):
        encode_input(desc)


def test_exact_description_reads_one_selection(view):
    db, input_id, desc = view
    assert db._record_input(desc).id == input_id
    reads = []

    @event.listens_for(db._engine, "before_cursor_execute")
    def record(conn, cursor, statement, parameters, context, executemany):
        if statement.startswith("SELECT") and Selection.__tablename__ in statement:
            reads.append(statement)

    assert db._description(input_id) == desc
    assert len(reads) == 1
    assert ".descriptor_key =" not in reads[0]


@pytest.mark.parametrize(
    "damage", ["missing", "text_id", "other_view", "wrong_root", "wrong_count", "digest", "descriptor"]
)
def test_exact_description_rejects_damaged_binding(view, damage):
    db, input_id, desc = view
    with db._repo.session() as session, session.begin():
        info = session.get(InputInfo, input_id)
        value = json.loads(info.description)
        block = session.get(Selection, value["indices_selection_id"])
        if damage == "missing":
            value["indices_selection_id"] = 99999
        elif damage == "text_id":
            value["indices_selection_id"] = str(block.id)
        elif damage == "other_view":
            block.view_input_id = block.root_input_id
        elif damage == "wrong_root":
            block.root_input_id = input_id
        elif damage == "wrong_count":
            # Leave the correct block in place. A descriptor lookup would
            # silently accept this reference to a second, incompatible block.
            spec = SelectionSpec.from_json(block.definition_json)
            count = desc.root_count + 1
            other = Selection(
                root_input_id=block.root_input_id,
                view_input_id=input_id,
                schema=block.schema,
                definition_json=spec.to_json(),
                expected_count=count,
                descriptor_key=descriptor_key(block.root_input_id, count, spec),
            )
            session.add(other)
            session.flush()
            value["indices_selection_id"] = other.id
        elif damage == "digest":
            spec = SelectionSpec.indices([0, 2, 2])
            block.definition_json = spec.to_json()
            block.descriptor_key = descriptor_key(block.root_input_id, desc.root_count, spec)
        else:
            block.descriptor_key = "0" * 64
        info.description = json.dumps(value)
    with pytest.raises(ValueError, match="selection|Selection"):
        db._description(input_id)
    if damage == "wrong_count":
        with pytest.raises(ValueError, match="selection"):
            db._record_input(desc)


def test_materializing_validated_indices_needs_no_json_round_trip(view, monkeypatch):
    db, input_id, desc = view

    def unexpected_serialization(*args, **kwargs):
        pytest.fail("validated input was re-encoded as a SelectionSpec")

    monkeypatch.setattr(SelectionSpec, "indices", unexpected_serialization)
    sim, _ = db._load(input_id)
    assert tuple(sim.get_index_list(sim.ancestor)) == desc.indices


@pytest.fixture
def halo(tmp_path):
    sim = write_snapshot(tmp_path / "snapshot")
    selected = sim[[2, 0, 2]]
    selected._halo_number = 1
    return selected


def _change_halo_number(session, input_id, number):
    info = session.get(InputInfo, input_id)
    data = json.loads(info.description)
    data["signature"][-2] = number
    info.description = json.dumps(data)


@pytest.mark.parametrize("operation", ["save", "fetch", "recover"])
def test_halo_receipts_reject_an_equal_number_of_a_different_type(tmp_path, halo, operation):
    result = ParamSum("mass").run(halo)
    path = tmp_path / "db"
    with pe.Database(path) as db:
        with pytest.warns(UserWarning, match="replayable selection"):
            ref = result.save(db)
        selection = next(iter(db.snapshots["snapshot"].selections))
        with db._repo.session() as session, session.begin():
            _change_halo_number(session, selection.input_id, True)

    with pe.Database(path) as db:
        if operation == "save":
            with pytest.raises(ValueError, match="replay description changed"):
                result.save(db)
        else:
            with pytest.raises(ValueError, match="conflicts with registered identity"):
                getattr(db, operation)(ref)
        assert db.versions(ref) == [ref]


def test_typed_halo_replay_preserves_aliases_and_rollback(tmp_path, halo):
    logical = LogicalSnapshotIdentity("project", "simulation", "099")
    desc = capture_input(halo, ConfiguredSnapshotIdentity({halo.ancestor.filename: logical}))
    path = tmp_path / "db"
    with pe.Database(path) as db:
        pk = db._record_input(desc).id
        assert db._record_input(replace(desc, location=str(tmp_path / "alias"))).id == pk
        with db._repo.session() as session:
            _change_halo_number(session, pk, 1.0)
            session.flush()
            with pytest.raises(ValueError, match="conflicts with registered identity"):
                db._description_in(session, pk)

    with pe.Database(path, read_only=True) as db:
        assert type(db._description(pk).signature[-2]) is int


def test_halo_replay_keeps_signed_float_zeros_equivalent(tmp_path, halo):
    with pe.Database(tmp_path / "db") as db:
        halo._halo_number = -0.0
        pk = db._record_input(capture_input(halo)).id
        halo._halo_number = 0.0
        assert db._record_input(capture_input(halo)).id == pk
        reloaded, _ = db._load(pk)
        assert type(reloaded._halo_number) is float and reloaded._halo_number == 0.0


def test_loaded_halo_identity_keeps_its_number_type(tmp_path, halo, monkeypatch):
    desc = capture_input(halo)
    with pe.Database(tmp_path / "db") as db:
        db._record_input(desc)
        loaded = db._repo.load_input(db.snapshots["snapshot"].input_id)
        changed = (*desc.signature[:-2], 1.0, desc.signature[-1])
        mismatched = replace(loaded, sim_identity=lambda sim: changed)
        monkeypatch.setattr(db._repo, "load_input", lambda *a, **kw: mismatched)
        with pytest.raises(ValueError, match="reloaded particle selection"):
            db._load_description(desc)
