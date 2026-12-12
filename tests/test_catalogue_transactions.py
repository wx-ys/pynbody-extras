"""Failure and concurrency boundaries of catalogue registration (SPIKE-0003)."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import numpy as np
import pynbody
import pytest
from pynbody.halo.number_array import HaloNumberCatalogue
from sqlalchemy import event
from sqlalchemy.exc import IntegrityError
from test_database import write_snapshot

import pynbodyext as pe
from pynbodyext.database.models import CatalogueBinding
from pynbodyext.orm.models import Catalogue, CatalogueObject, DataObject


def test_interrupted_catalogue_keeps_ordered_prefix_and_can_resume(tmp_path, monkeypatch):
    sim = write_snapshot(tmp_path / "snapshot_099")
    sim["grp"] = np.array([5, 7, 8, 6])
    native = HaloNumberCatalogue(sim, array="grp")
    # Deliberately distinct from membership order and sorted halo numbers.
    order = [8, 5, 6, 7]
    monkeypatch.setattr(native, "keys", lambda: order)
    with pe.Database(tmp_path / "db") as db, pe.Database(db.path, read_only=True) as reader:
        snap = db.register(sim, simulation="box", snapshot="099")
        # Fail at the SQLite boundary, independently of how many statements the writer issues.
        table = CatalogueObject.__tablename__
        with db._engine.begin() as conn:
            conn.exec_driver_sql(
                f"CREATE TRIGGER stop_third BEFORE INSERT ON {table} "
                f"WHEN (SELECT count(*) FROM {table}) = 2 "
                "BEGIN SELECT RAISE(ABORT, 'third halo rejected'); END"
            )
        with pytest.raises(IntegrityError, match="third halo rejected"):
            db.register_catalogue(snap, native, name="groups")

        observed = reader.snapshots["099"].catalogues["groups"]
        prefix = [(halo.number, halo.object_id) for halo in observed.halos]
        assert [number for number, _ in prefix] == order[:2]

        with db._engine.begin() as conn:
            conn.exec_driver_sql("DROP TRIGGER stop_third")
        resumed = db.register_catalogue(snap, native, name="groups")
        assert resumed.catalogue_id == observed.catalogue_id
        completed = [(halo.number, halo.object_id) for halo in observed.halos]
        assert [number for number, _ in completed] == order
        assert completed[:2] == prefix


def test_two_writers_with_conflicting_hosts_never_reparent_a_subhalo(tmp_path):
    sim = write_snapshot(tmp_path / "snapshot_099")
    sim["grp"] = np.array([5, 5, 8, 8])
    path = tmp_path / "db"
    with pe.Database(path) as db:
        snap = db.register(sim, simulation="box", snapshot="099")
        db.register_catalogue(snap, HaloNumberCatalogue(sim, array="grp"), name="groups")

    start = Barrier(2, timeout=10)

    def register(host_number):
        with pe.Database(path) as writer:
            host = writer.snapshots["099"].halos[host_number]
            start.wait()
            return host.subhalos.register(42).object_id

    with ThreadPoolExecutor(max_workers=2) as pool:
        attempts = {host: pool.submit(register, host) for host in (5, 8)}
    winners = [host for host, future in attempts.items() if future.exception() is None]
    assert len(winners) == 1
    winner = winners[0]
    loser = 8 if winner == 5 else 5
    with pytest.raises(ValueError, match="conflict"):
        attempts[loser].result()
    with pe.Database(path, read_only=True) as reader:
        snap = reader.snapshots["099"]
        assert [sub.object_id for sub in snap.subhalos] == [attempts[winner].result()]
        assert snap.subhalos[42].host.number == winner
        assert len(snap.halos[loser].subhalos) == 0


@pytest.mark.parametrize("kind", ["halo", "subhalo"])
@pytest.mark.parametrize("repeat", [False, True])
def test_catalogue_hierarchy_read_once_per_write_and_revalidated_after_commit(tmp_path, kind, repeat):
    sim = write_snapshot(tmp_path / "snapshot_099")
    with pe.Database(tmp_path / "db") as db:
        snap = db.register(sim, simulation="box", snapshot="099")
        repo = db._repo
        catalogue = repo.register_catalogue(snap.input_id, "groups", finder="finder")
        host_id = repo.register_catalogue_object(catalogue.id, 8).id if kind == "subhalo" else None
        if repeat:
            repo.register_catalogue_object(catalogue.id, 5, kind=kind, host_id=host_id)

        trace = []

        @event.listens_for(db._engine, "before_cursor_execute")
        def record_hierarchy(conn, cursor, statement, parameters, context, executemany):
            if statement.startswith("SELECT") and DataObject.__tablename__ in statement:
                trace.append("hierarchy")

        @event.listens_for(db._engine, "commit")
        def record_commit(conn):
            trace.append("commit")

        result = repo.register_catalogue_object(catalogue.id, 5, kind=kind, host_id=host_id)
        assert trace == ["hierarchy", "commit", "hierarchy"]
        assert result.catalogue.root_input.id == snap.input_id
        assert result.host_id == host_id


def test_bad_catalogue_precedes_host_checks_and_missing_host_precedes_conflict(tmp_path):
    sim = write_snapshot(tmp_path / "snapshot_099")
    with pe.Database(tmp_path / "db") as db:
        snap = db.register(sim, simulation="box", snapshot="099")
        repo = db._repo
        cat = repo.register_catalogue(snap.input_id, "groups", finder="finder")
        host = repo.register_catalogue_object(cat.id, 5)
        repo.register_catalogue_object(cat.id, 42, kind="subhalo", host_id=host.id)
        with pytest.raises(KeyError, match="unknown catalogue host"):
            repo.register_catalogue_object(cat.id, 42, kind="subhalo", host_id=999)
        with repo.session() as session, session.begin():
            session.get(Catalogue, cat.id).finder = "broken"
        with pytest.raises(ValueError, match="stored catalogue metadata"):
            repo.register_catalogue_object(cat.id, 42, kind="subhalo", host_id=999)


@pytest.mark.parametrize("race", ["catalogue", "binding", "conflicting-binding"])
def test_concurrent_first_registration_of_catalogue_metadata(tmp_path, race):
    sim = write_snapshot(tmp_path / "snapshot_099")
    path = tmp_path / "db"
    with pe.Database(path) as db:
        snap = db.register(sim, simulation="box", snapshot="099")
        if race != "catalogue":
            # Keep the namespace but leave the adapter binding unclaimed.
            db._repo.register_catalogue(snap.input_id, "groups", finder="pynbody.halo.number_array.HaloNumberCatalogue")

    start = Barrier(2, timeout=10)
    observed_missing = Barrier(2, timeout=10)
    target = Catalogue if race == "catalogue" else CatalogueBinding

    def register(numbers):
        root = pynbody.load(str(tmp_path / "snapshot_099"))
        root["grp"] = np.repeat(numbers, 2)
        native = HaloNumberCatalogue(root, array="grp")
        with pe.Database(path) as writer:
            snapshot = writer.snapshots["099"]
            checked = False

            @event.listens_for(writer._engine, "after_cursor_execute")
            def meet_on_unprotected_read(conn, cursor, statement, parameters, context, executemany):
                nonlocal checked
                if not checked and statement.startswith("SELECT") and f"FROM {target.__tablename__}" in statement:
                    checked = True
                    # Reproduce the race on an unlocked probe only. A writer with
                    # BEGIN IMMEDIATE already excludes its peer until commit.
                    if not conn.connection.driver_connection.in_transaction:
                        observed_missing.wait()

            start.wait()
            return writer.register_catalogue(snapshot, native, name="groups").catalogue_id

    options = [(5, 8), (6, 9) if race == "conflicting-binding" else (5, 8)]
    with ThreadPoolExecutor(max_workers=2) as pool:
        attempts = [pool.submit(register, numbers) for numbers in options]
    if race == "conflicting-binding":
        winner = next(i for i, future in enumerate(attempts) if future.exception() is None)
        with pytest.raises(ValueError, match="catalogue membership changed"):
            attempts[1 - winner].result()
    else:
        assert attempts[0].result() == attempts[1].result()
        winner = 0
    with pe.Database(path, read_only=True) as reader:
        registered = reader.snapshots["099"].catalogues["groups"]
        assert registered.catalogue_id == attempts[winner].result()
        assert tuple(halo.number for halo in registered.halos) == options[winner]
