"""Durable SQLite settings, live snapshots and WAL recovery for Database."""

import os
import sqlite3
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from threading import Barrier

import pytest
from test_database import write_snapshot

from pynbodyext import Database
from pynbodyext.properties import ParamSum


def test_default_keeps_persistent_journal_and_explicit_delete_switches_back(tmp_path):
    path = tmp_path / "db"
    with Database(path, journal_mode=None) as db:
        original = db.database_id
        assert db.journal_mode == "delete"
        assert db.synchronous == "FULL"
        assert db.wal_size_bytes == 0
        with pytest.raises(ValueError, match="WAL"):
            db.checkpoint()
    with Database(path, journal_mode="WAL", wal_autocheckpoint=7) as db:
        assert db.journal_mode == "wal"
        assert db.wal_autocheckpoint == 7
        with db._engine.connect() as first, db._engine.connect() as second:
            for conn in (first, second):
                assert conn.exec_driver_sql("PRAGMA journal_mode").scalar_one() == "wal"
                assert conn.exec_driver_sql("PRAGMA synchronous").scalar_one() == 2
                assert conn.exec_driver_sql("PRAGMA wal_autocheckpoint").scalar_one() == 7
                assert conn.exec_driver_sql("PRAGMA foreign_keys").scalar_one() == 1
    with Database(path, journal_mode=None) as db:
        assert db.journal_mode == "wal" and db.database_id == original
        assert db.synchronous == "FULL"
    with Database(path, journal_mode="delete") as db:
        assert db.journal_mode == "delete" and db.database_id == original
        assert db.synchronous == "FULL"


@pytest.mark.parametrize(
    "options",
    [
        {"journal_mode": "wal; DROP TABLE x"},
        {"journal_mode": 0},
        {"journal_mode": "off"},
        {"wal_autocheckpoint": True},
        {"wal_autocheckpoint": -1},
        {"wal_autocheckpoint": 2**31},
    ],
)
def test_invalid_configuration_never_creates_database(tmp_path, options):
    with pytest.raises(ValueError):
        Database(tmp_path / "missing", **options)
    assert not list(tmp_path.iterdir())


def test_readonly_and_closed_maintenance(tmp_path):
    path = tmp_path / "db"
    with Database(path, journal_mode="wal") as db:
        original = db.database_id
    for options in ({"journal_mode": "delete"}, {"wal_autocheckpoint": 0}):
        with pytest.raises(PermissionError):
            Database(path, read_only=True, **options)
    with Database(path, read_only=True) as reader:
        assert reader.journal_mode == "wal" and reader.synchronous == "FULL"
        with pytest.raises(PermissionError):
            reader.checkpoint()
        copy = reader.backup(tmp_path / "snapshot")
    with Database(copy, read_only=True) as snapshot:
        assert snapshot.database_id == original
    with pytest.raises(RuntimeError, match="closed"):
        db.checkpoint()
    with pytest.raises(RuntimeError, match="closed"):
        db.backup(tmp_path / "missing")
    for name in ("journal_mode", "synchronous", "wal_size_bytes", "wal_autocheckpoint"):
        with pytest.raises(RuntimeError, match="closed"):
            getattr(db, name)


@pytest.mark.parametrize("threshold", [0, 1])
def test_auto_checkpoint_changes_main_file_only_at_configured_threshold(tmp_path, threshold):
    with Database(tmp_path / "db", journal_mode="wal", wal_autocheckpoint=threshold) as db:
        db.checkpoint("truncate")
        before = db.path.read_bytes()
        with db._engine.begin() as conn:
            conn.exec_driver_sql("CREATE TABLE probe(value)")
        assert db.wal_size_bytes > 0
        assert (db.path.read_bytes() != before) == bool(threshold)
        assert db.checkpoint("restart").busy == 0
        assert db.path.read_bytes() != before


def test_unpatched_sqlite_warns_on_writable_wal_open(tmp_path, monkeypatch):
    monkeypatch.setattr(sqlite3, "sqlite_version_info", (3, 50, 4))
    with pytest.warns(RuntimeWarning, match="WAL-reset"), Database(tmp_path / "db", journal_mode="wal") as db:
        assert db.synchronous == "FULL"


def test_long_reader_defers_checkpoint_until_snapshot_ends(tmp_path):
    with Database(tmp_path / "db", journal_mode="wal", wal_autocheckpoint=1) as db:
        assert db.wal_autocheckpoint == 1
        with db._engine.begin() as writer:
            writer.exec_driver_sql("CREATE TABLE probe(value)")
        assert db.checkpoint().checkpointed_frames > 0
        assert db.checkpoint("TRUNCATE") == (0, 0, 0)
        with Database(db.path, read_only=True) as reader, reader._engine.connect() as conn:
            conn.exec_driver_sql("BEGIN")
            assert conn.exec_driver_sql("SELECT * FROM probe").all() == []
            with db._engine.begin() as writer:
                writer.exec_driver_sql("INSERT INTO probe VALUES (1)")
            assert conn.exec_driver_sql("SELECT * FROM probe").all() == []
            status = db.checkpoint()
            assert status.checkpointed_frames < status.log_frames
            assert db.wal_size_bytes > 0
        completed = db.checkpoint("full")
        assert completed.busy == 0 and completed.log_frames == completed.checkpointed_frames > 0
        assert db.checkpoint("truncate") == (0, 0, 0)
        assert db.wal_size_bytes == 0
        with pytest.raises(ValueError, match="checkpoint"):
            db.checkpoint("invalid)")


def test_online_backup_includes_committed_wal_and_excludes_uncommitted_changes(tmp_path):
    path = tmp_path / "live # 数据.sqlite"
    dest = tmp_path / "copy # 数据.sqlite"
    with Database(path, journal_mode="wal", wal_autocheckpoint=0) as db:
        db.checkpoint("truncate")
        ref = ParamSum("mass").run(write_snapshot(tmp_path / "snap"), database=db).store_ref
        assert db.wal_size_bytes > 0
        with db._engine.connect() as writer:
            writer.exec_driver_sql("BEGIN IMMEDIATE")
            writer.exec_driver_sql("DELETE FROM pynbodyext_database_namespace")
            assert db.backup(dest) == dest
        with Database(dest, read_only=True) as copy:
            assert copy.database_id == db.database_id
            assert copy.fetch(ref).value == 10
            assert copy.journal_mode == "delete"
        for target in (path, dest, path.with_name(path.name + "-journal")):
            with pytest.raises((FileExistsError, ValueError)):
                db.backup(target)
        assert db.fetch(ref).value == 10
    with closing(sqlite3.connect(dest)) as conn:
        assert conn.execute("PRAGMA integrity_check").fetchall() == [("ok",)]


def test_failed_backup_never_publishes_partial_file(tmp_path, monkeypatch):
    with Database(tmp_path / "db", journal_mode="delete") as db:
        target = tmp_path / "copy"
        stale = tmp_path / "copy-wal"
        stale.write_bytes(b"existing")
        with pytest.raises(FileExistsError):
            db.backup(target)
        assert stale.read_bytes() == b"existing"
        before = set(tmp_path.iterdir())

        def fail(*args):
            raise OSError("publish failed")

        monkeypatch.setattr(os, "rename" if os.name == "nt" else "link", fail)
        with pytest.raises(OSError, match="publish failed"):
            db.backup(tmp_path / "other")
        assert set(tmp_path.iterdir()) == before


def test_concurrent_wal_open_and_writes(tmp_path):
    path = tmp_path / "concurrent"
    barrier = Barrier(3)

    def write(i):
        barrier.wait(timeout=15)
        with Database(path, journal_mode="wal") as db:
            with db._engine.begin() as conn:
                conn.exec_driver_sql("CREATE TABLE IF NOT EXISTS marks(value)")
                conn.exec_driver_sql("INSERT INTO marks VALUES (?)", (i,))
            return db.database_id

    with ThreadPoolExecutor(max_workers=3) as pool:
        ids = set(pool.map(write, range(3)))
    with Database(path, read_only=True) as reader, reader._engine.connect() as conn:
        assert ids == {reader.database_id}
        assert conn.exec_driver_sql("SELECT value FROM marks ORDER BY value").scalars().all() == [0, 1, 2]


@pytest.mark.parametrize("journal", ["delete", "wal"])
def test_database_after_abrupt_process_exit(tmp_path, journal):
    path = tmp_path / "crashed.sqlite"
    script = """
import os, sys
from pynbodyext import Database

db = Database(sys.argv[1], journal_mode=sys.argv[2], wal_autocheckpoint=0)
assert db.journal_mode == sys.argv[2] and db.synchronous == 'FULL'
with db._engine.begin() as conn:
    conn.exec_driver_sql('CREATE TABLE probe(value)')
    conn.exec_driver_sql('INSERT INTO probe VALUES (42)')
pending = db._engine.connect()
pending.exec_driver_sql('INSERT INTO probe VALUES (99)')
os._exit(0)
"""
    subprocess.run([sys.executable, "-c", script, str(path), journal], check=True, timeout=90)
    with Database(path, journal_mode=None) as db, db._engine.connect() as conn:
        assert db.database_id and db.journal_mode == journal
        assert conn.exec_driver_sql("PRAGMA integrity_check").scalar_one() == "ok"
        assert conn.exec_driver_sql("SELECT value FROM probe").scalars().all() == [42]


def test_online_backup_limits_busy_retries_and_cleans_up(tmp_path, monkeypatch):
    from pynbodyext.sql import sqlite as _sqlite

    class Busy:
        def backup(self, destination, **kwargs):
            for _ in range(3):
                kwargs["progress"](sqlite3.SQLITE_BUSY, 1, 1)
            pytest.fail("busy timeout was not enforced")

    ticks = iter([0.0, 1.0, 6.0])
    monkeypatch.setattr(_sqlite, "monotonic", lambda: next(ticks))
    with pytest.raises(TimeoutError, match="backup"):
        _sqlite.backup(Busy(), tmp_path / "db", tmp_path / "dest")
    assert not list(tmp_path.iterdir())


def test_journal_open_retries_extended_busy_but_propagates_other_errors():
    from pynbodyext.sql import sqlite as _sqlite

    class Recovering:
        def __init__(self, code):
            self.code = code
            self.calls = 0

        def execute(self, statement):
            self.calls += 1
            if self.calls == 1:
                exc = sqlite3.OperationalError("recovery")
                exc.sqlite_errorcode = self.code
                raise exc
            return self

        def fetchone(self):
            return ("delete",)

    driver = Recovering(sqlite3.SQLITE_BUSY_RECOVERY)
    _sqlite.open_journal(driver, "delete")
    assert driver.calls == 2
    driver = Recovering(sqlite3.SQLITE_READONLY)
    with pytest.raises(sqlite3.OperationalError, match="recovery"):
        _sqlite.open_journal(driver, "delete")
    assert driver.calls == 1
