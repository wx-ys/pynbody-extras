"""SQLite schema setup is atomic and ordinary reopens stay read-only."""

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from threading import Barrier

import pytest

sa = pytest.importorskip("sqlalchemy")

from pynbodyext import Database
from pynbodyext.core.calculate.store import SQLAlchemyResultStore
from pynbodyext.orm import AnalysisRepository


@pytest.fixture
def statements():
    """Trace the real SQLite transaction, including implicit driver statements."""
    sql = []

    def record(dbapi, _record):
        dbapi.set_trace_callback(lambda statement: sql.append(statement.strip().upper()))

    sa.event.listen(sa.engine.Engine, "connect", record)
    try:
        yield sql
    finally:
        sa.event.remove(sa.engine.Engine, "connect", record)


@pytest.mark.parametrize("owner", [Database, AnalysisRepository, SQLAlchemyResultStore])
def test_schema_writes_share_one_real_transaction(tmp_path, statements, owner):
    path = tmp_path / "new.sqlite"
    if owner is Database:
        with Database(path) as db:
            assert db.database_id
            with db._engine.connect() as conn:
                assert conn.exec_driver_sql("PRAGMA foreign_keys").scalar() == 1
    else:
        owner(f"sqlite:///{path}").engine.dispose()
    writes = [s.split()[0] for s in statements if s.startswith(("BEGIN", "CREATE", "INSERT", "COMMIT"))]
    assert writes.count("CREATE") > 1
    assert writes[0] == "BEGIN" and writes[-1] == "COMMIT"
    assert writes.count("BEGIN") == writes.count("COMMIT") == 1
    if owner is Database:
        assert writes.count("INSERT") == 1


def test_late_schema_failure_rolls_back_only_the_new_schema_and_allows_retry(tmp_path):
    path = tmp_path / "existing.sqlite"
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("CREATE TABLE existing (value INTEGER)")
        conn.execute("INSERT INTO existing VALUES (42)")
        conn.commit()

    def fail_late(_conn, _cursor, sql, *_):
        if "CREATE TABLE pynbodyext_stored_results" in sql:
            raise RuntimeError("failed to create cache pointers")

    sa.event.listen(sa.engine.Engine, "before_cursor_execute", fail_late)
    try:
        with pytest.raises(RuntimeError, match="cache pointers"):
            Database(path)
    finally:
        sa.event.remove(sa.engine.Engine, "before_cursor_execute", fail_late)
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall() == [("existing",)]
        assert conn.execute("SELECT value FROM existing").fetchone() == (42,)
    with Database(path) as db:
        assert db.database_id


def test_complete_reopen_avoids_writes_and_missing_namespace_is_repaired(tmp_path, statements):
    path = tmp_path / "db"
    with Database(path) as db:
        original = db.database_id
    statements.clear()
    with Database(path) as db:
        assert db.database_id == original
    assert not any(s.startswith(("BEGIN IMMEDIATE", "INSERT", "UPDATE", "DELETE", "CREATE")) for s in statements)
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("DELETE FROM pynbodyext_database_namespace")
        conn.commit()
    with Database(path) as db:
        assert db.database_id and db.database_id != original


def test_simultaneous_first_open_uses_one_database_identity(tmp_path):
    start = Barrier(3)

    def open_db(_):
        start.wait(timeout=10)
        with Database(tmp_path / "shared.sqlite") as db:
            return db.database_id

    with ThreadPoolExecutor(max_workers=3) as pool:
        ids = set(pool.map(open_db, range(3)))
    with Database(tmp_path / "shared.sqlite", read_only=True) as db:
        assert ids == {db.database_id}


def test_explicit_engine_begin_and_custom_store_prefix_survive_setup(tmp_path):
    engine = sa.create_engine(f"sqlite:///{tmp_path / 'external.sqlite'}")

    @sa.event.listens_for(engine, "begin")
    def explicit_begin(conn):
        conn.exec_driver_sql("BEGIN")

    try:
        AnalysisRepository(engine, create=False)
        SQLAlchemyResultStore(engine, create=False)
        assert not sa.inspect(engine).get_table_names()
        AnalysisRepository(engine)
        SQLAlchemyResultStore(engine, table_prefix="other_")
        names = set(sa.inspect(engine).get_table_names())
        assert {"other_result_versions", "other_stored_results", "pynbodyext_orm_simulations"} <= names
        assert "pynbodyext_stored_results" not in names
    finally:
        engine.dispose()


def test_attached_schema_is_checked_even_when_main_has_all_store_tables(tmp_path):
    engine = sa.create_engine(f"sqlite:///{tmp_path / 'main.sqlite'}")

    @sa.event.listens_for(engine, "connect")
    def attach(dbapi, _record):
        dbapi.execute("ATTACH DATABASE ':memory:' AS extra")

    try:
        SQLAlchemyResultStore(engine)
        translated = engine.execution_options(schema_translate_map={None: "extra"})
        SQLAlchemyResultStore(translated)
        assert set(sa.inspect(engine).get_table_names(schema="extra")) == {
            "pynbodyext_stored_results",
            "pynbodyext_result_versions",
        }
        with engine.connect() as conn:
            conn.exec_driver_sql("PRAGMA query_only=ON")
        SQLAlchemyResultStore(translated)
        SQLAlchemyResultStore(engine, table_prefix="PYNBODYEXT_")
    finally:
        engine.dispose()


def test_explicit_autocommit_engine_keeps_its_transaction_policy(tmp_path, statements):
    engine = sa.create_engine(f"sqlite:///{tmp_path / 'store.sqlite'}", isolation_level="AUTOCOMMIT")
    try:
        SQLAlchemyResultStore(engine)
        assert not any(s.startswith("BEGIN") for s in statements)
        assert sa.inspect(engine).has_table("pynbodyext_result_versions")
    finally:
        engine.dispose()
