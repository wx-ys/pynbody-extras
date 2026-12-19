"""Exercise the same Database workflows against real SQL connections."""

import os
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from uuid import uuid4

import pytest
from sqlalchemy import URL, create_engine, make_url
from sqlalchemy.exc import DBAPIError
from sqlalchemy.schema import CreateSchema, DropSchema

from pynbodyext import Database
from pynbodyext.properties import ParamSum
from test_database import write_snapshot


@pytest.fixture(params=["sqlite", "postgresql"] if os.environ.get("PYNBODYEXT_TEST_POSTGRESQL_URL") else ["sqlite"])
def url(request, tmp_path):
    if request.param == "sqlite":
        yield URL.create("sqlite", database=str(tmp_path / "数据库 #1.sqlite"))
        return
    target = os.environ["PYNBODYEXT_TEST_POSTGRESQL_URL"]
    base = make_url(target)
    assert base.get_backend_name() == "postgresql"
    schema = "pynbodyext_test_" + uuid4().hex
    if base.drivername == "postgresql":
        base = base.set(drivername="postgresql+psycopg")
    engine = create_engine(base)
    try:
        with engine.begin() as connection:
            connection.execute(CreateSchema(schema))
        try:
            yield base.update_query_dict({"options": f"-csearch_path={schema}"})
        finally:
            with engine.begin() as connection:
                connection.execute(DropSchema(schema, cascade=True))
    finally:
        engine.dispose()


def test_sql_backend_reopen_refresh_and_read_only(url, tmp_path):
    sim = write_snapshot(tmp_path / "snap")
    calc = ParamSum("mass")
    with Database(url) as db:
        identity = db.database_id
        ref = calc.run(sim).save(db, name="mass")
        hit = calc.run(sim, database=db)
        assert hit.from_store and hit.store_ref == ref
        sim["mass"] *= 2
        refreshed = calc.run(sim, database=db, mode="refresh")
        assert refreshed.store_ref != ref
        study = db.study(objects=[db.snapshots["snap"]], calculations={"mass": calc})
        study.save(name="comparison")
    with Database(url, read_only=True) as db:
        assert db.database_id == identity
        assert db.fetch(ref).value == 10
        assert db.snapshots["snap"].results["mass"].value == 20
        assert db.studies["comparison"].collect().cell(db.snapshots["snap"], "mass").value == 20
        with pytest.raises(PermissionError):
            db.recover(ref)
        with db._engine.begin() as conn, pytest.raises(DBAPIError):
            conn.exec_driver_sql("DELETE FROM pynbodyext_database_namespace WHERE 1=0")


def test_concurrent_first_open(url):
    barrier = Barrier(3)

    def open_database(_):
        barrier.wait(timeout=15)
        with Database(url) as db:
            return db.database_id

    with ThreadPoolExecutor(max_workers=3) as pool:
        assert len(set(pool.map(open_database, range(3)))) == 1


def test_injected_backend_is_scoped_to_one_engine(tmp_path):
    from pynbodyext.sql import SQLiteBackend

    seen = []

    class Custom(SQLiteBackend):
        def begin_registration(self, connection):
            seen.append(connection.engine)
            super().begin_registration(connection)

    sim = write_snapshot(tmp_path / "snap")
    with Database(tmp_path / "one", backend=Custom()) as db, Database(tmp_path / "two") as other:
        for dest in (db, other):
            ParamSum("mass").run(sim).save(dest)
        assert set(seen) == {db._engine}


def test_url_strings_and_standalone_adapters_share_the_default_driver(url):
    from pynbodyext.orm import AnalysisRepository
    from pynbodyext.sql import SQLAlchemyResultStore

    plain = url.set(drivername=url.get_backend_name())
    with Database(plain.render_as_string(hide_password=False)) as db:
        assert db.database_id
        for adapter in (AnalysisRepository, SQLAlchemyResultStore):
            other = adapter(plain)
            try:
                assert other.engine.dialect.driver == db._engine.dialect.driver
            finally:
                other.engine.dispose()
        if plain.drivername == "postgresql":
            assert db.path is None
            for attr in ("journal_mode", "wal_autocheckpoint", "synchronous", "wal_size_bytes"):
                with pytest.raises(NotImplementedError, match="SQLite"):
                    getattr(db, attr)
            with pytest.raises(NotImplementedError, match="SQLite"):
                db.backup("unsupported")
            with pytest.raises(NotImplementedError, match="SQLite"):
                db.checkpoint()


def test_invalid_backend_options_fail_before_connecting(tmp_path):
    from pynbodyext.sql import PostgreSQLBackend

    with pytest.raises(ValueError, match="SQLite"):
        Database("postgresql://localhost/unused", journal_mode="wal")
    with pytest.raises(ValueError, match="dialect"):
        Database(tmp_path / "unused", backend=PostgreSQLBackend())
    with pytest.raises(ValueError, match="unsupported SQL backend") as exc:
        Database("unknown://client:private@host/db")
    assert "private" not in str(exc.value)
    assert not list(tmp_path.iterdir())


def test_repeated_separator_in_a_path_stays_local(tmp_path):
    path = tmp_path / "local.sqlite"
    target = path.as_posix().replace(":/", "://", 1) if os.name == "nt" else f"{tmp_path}//local.sqlite"
    with Database(target) as db:
        assert db.path == path


def test_selection_registration_uses_the_engine_policy(url, tmp_path):
    from pynbodyext.calculate import LogicalSnapshotIdentity
    from pynbodyext.orm import SelectionSpec
    from pynbodyext.sql import PostgreSQLBackend, SQLiteBackend
    from test_orm_selections import snapshot

    calls = []
    base = SQLiteBackend if url.get_backend_name() == "sqlite" else PostgreSQLBackend

    class ObserveRegistration(base):
        def begin_registration(self, connection):
            calls.append(connection.engine)
            super().begin_registration(connection)

    with Database(url, backend=ObserveRegistration()) as db:
        db.bind_loader("custom", snapshot)
        identity = LogicalSnapshotIdentity("project", "sim", "099", loader_id="custom")
        root = db._repo.register_input(identity, location=str(tmp_path / "snap"))
        loaded = db._repo.load_input(root.id)
        calls.clear()
        db._repo.register_selection(loaded, SelectionSpec.indices([1, 2]))
        assert calls == [db._engine]
