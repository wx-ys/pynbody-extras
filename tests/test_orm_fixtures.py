"""Only empty schemas may be reused between file-backed ORM test cases."""

from pathlib import Path

import pytest

sa = pytest.importorskip("sqlalchemy")

from pynbodyext import orm
from pynbodyext.core.calculate.store import SQLAlchemyResultStore


@pytest.mark.parametrize("case", ["first", "second"])
def test_logic_cases_have_private_in_memory_metadata(memory_metadata, case):
    repo = orm.AnalysisRepository(memory_metadata, create=False)
    with repo.engine.begin() as conn:
        assert conn.exec_driver_sql("PRAGMA database_list").one()[2] == ""
        assert conn.exec_driver_sql("PRAGMA foreign_keys").scalar_one() == 1
        assert set(sa.inspect(conn).get_table_names()) == set(orm.Base.metadata.tables)
        conn.exec_driver_sql("CREATE TABLE fixture_probe (name TEXT)")


@pytest.mark.parametrize("case", ["first", "second"])
def test_schema_copies_are_empty_and_independent(tmp_path, metadata_url, payload_url, case):
    repo = orm.AnalysisRepository(metadata_url, create=False)
    store = SQLAlchemyResultStore(payload_url, create=False)
    try:
        assert repo.engine.url != store.engine.url
        with repo.engine.connect() as conn:
            assert conn.exec_driver_sql("PRAGMA foreign_keys").scalar_one() == 1
            assert set(sa.inspect(conn).get_table_names()) == set(orm.Base.metadata.tables)
            for table in orm.Base.metadata.tables.values():
                assert conn.scalar(sa.select(sa.func.count()).select_from(table)) == 0
        assert store.list_refs() == []
        for engine in (repo.engine, store.engine):
            assert Path(engine.url.database).parent == tmp_path
            with engine.begin() as conn:
                # A previously shared copy would retain this marker on the second use.
                conn.exec_driver_sql("CREATE TABLE fixture_probe (name TEXT)")
                conn.exec_driver_sql("INSERT INTO fixture_probe VALUES (?)", (case,))
    finally:
        repo.engine.dispose()
        store.engine.dispose()
