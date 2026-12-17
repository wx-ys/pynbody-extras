"""Catalogue batches retain ordered keys and isolate failed particle bindings."""

import numpy as np
import pytest
from pynbody.halo.number_array import HaloNumberCatalogue
from sqlalchemy import event, select
from sqlalchemy.exc import IntegrityError
from test_database import write_snapshot

from pynbodyext import Database
from pynbodyext.database.models import ObjectSelection
from pynbodyext.orm.models import CatalogueObject, Selection


@pytest.fixture
def registered_root(tmp_path):
    sim = write_snapshot(tmp_path / "snap")
    sim["grp"] = np.array([5, 7, 8, 6])
    with Database(tmp_path / "db") as db:
        root = db.register(sim, simulation="run", snapshot="0")
        yield db, root, sim, HaloNumberCatalogue(sim, array="grp")


def _changing_commits(db):
    changed = []

    @event.listens_for(db._engine, "begin")
    def start(conn):
        conn.info["before"] = conn.connection.driver_connection.total_changes

    @event.listens_for(db._engine, "commit")
    def finish(conn):
        rows = conn.connection.driver_connection.total_changes - conn.info["before"]
        if rows:
            changed.append(rows)

    return changed


def test_catalogue_namespace_binding_and_inventory_share_one_commit(registered_root, monkeypatch):
    db, root, _, native = registered_root
    order = [8, 5, 6, 7]
    monkeypatch.setattr(native, "keys", lambda: order)
    commits = _changing_commits(db)
    inserts = []

    @event.listens_for(db._engine, "before_cursor_execute")
    def observe(conn, cursor, statement, params, context, many):
        if statement.startswith(f"INSERT INTO {CatalogueObject.__tablename__} "):
            inserts.append(len(params) if many else 1)

    cat = db.register_catalogue(root, native, name="groups")
    repeat = db.register_catalogue(root, native, name="groups")
    assert cat.catalogue_id == repeat.catalogue_id
    assert [obj.number for obj in repeat.halos] == order
    assert commits == [6]
    assert inserts == [4]


def test_after_insert_rejection_preserves_only_the_accepted_prefix(registered_root):
    db, root, _, native = registered_root
    table = CatalogueObject.__tablename__
    with db._engine.begin() as conn:
        conn.exec_driver_sql(
            f"CREATE TRIGGER reject_third AFTER INSERT ON {table} "
            f"WHEN (SELECT count(*) FROM {table}) = 3 "
            "BEGIN SELECT RAISE(FAIL, 'rejected'); END"
        )
    with pytest.raises(IntegrityError, match="rejected"):
        db.register_catalogue(root, native, name="groups")
    assert [halo.number for halo in root.halos] == list(native.keys())[:2]


def test_subhalo_and_exact_selection_share_one_commit(registered_root):
    db, root, sim, native = registered_root
    host = db.register_catalogue(root, native, name="groups").halos[5]
    commits = _changing_commits(db)
    child = host.subhalos.register("a", particles=sim[[0, 1, 0]])
    same = host.subhalos.register("a", particles=sim[[0, 1, 0]])
    assert same.object_id == child.object_id
    assert same.input_id == child.input_id
    assert len(commits) == 1


def test_rejected_subhalo_binding_rolls_back_object_and_selection(registered_root):
    db, root, sim, native = registered_root
    host = db.register_catalogue(root, native, name="groups").halos[5]
    with db._engine.begin() as conn:
        conn.exec_driver_sql(
            f"CREATE TRIGGER stop_binding BEFORE INSERT ON {ObjectSelection.__tablename__} "
            "BEGIN SELECT RAISE(ABORT, 'binding rejected'); END"
        )
    with pytest.raises(IntegrityError, match="binding rejected"):
        host.subhalos.register("a", particles=sim[[0]])
    assert not list(host.subhalos)
    with db._repo.session() as session:
        assert session.scalar(select(Selection)) is None
    with db._engine.begin() as conn:
        conn.exec_driver_sql("DROP TRIGGER stop_binding")
    assert host.subhalos.register("a", particles=sim[[0]]).input_id
