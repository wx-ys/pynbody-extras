"""One publication binds a recoverable version, its history and the correct output names."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Event

import pytest
from test_result_versions import save, snapshot

from pynbodyext.calculate import InMemoryResultStore, Pipeline
from pynbodyext.calculate.store import SignatureMismatchError
from pynbodyext.properties import ParamSum


def test_ambiguous_stored_ids_and_unrelated_calculators_never_relabel_outputs():
    store = InMemoryResultStore()
    m, x = ParamSum("mass"), ParamSum("x")
    plan = Pipeline({"mass": m, "stored:2": x})
    sim = snapshot(6)
    sim["x"][:] = [1, 2]
    first = plan.run(sim, store=store)
    second = plan.run(sim, store=store, reuse=False)
    a, b = (store.fetch(r.store_ref) for r in (first, second))
    assert a.get("stored:2") == a.node("stored:2").record.value == 3
    assert set(a.nodes).isdisjoint(b.nodes)
    assert set(a.named).isdisjoint(a.nodes)
    with pytest.raises(SignatureMismatchError, match="calculator"):
        store.get(sim_signature=a.store_ref.sim_signature, calculator_signature=plan.to_signature(), calculator=m)


def test_shared_static_pool_excludes_other_threads_until_rollback():
    sa = pytest.importorskip("sqlalchemy")
    from pynbodyext.sql import SQLAlchemyResultStore

    engine = sa.create_engine("sqlite://", poolclass=sa.pool.StaticPool, connect_args={"check_same_thread": False})
    writer = SQLAlchemyResultStore(engine)
    reader = SQLAlchemyResultStore(engine.execution_options())
    first = save(writer, 10)
    started, finished = Event(), Event()
    observed = []

    def read_history():
        started.set()
        try:
            return reader.list_versions(first)
        finally:
            finished.set()

    def interrupt(conn, cursor, statement, parameters, context, many):
        if statement.startswith("INSERT INTO pynbodyext_result_versions"):
            observed.append(executor.submit(read_history))
            assert started.wait(10)
            assert not finished.wait(0.3), "shared connection exposed an uncommitted version"
            raise RuntimeError("interrupt writer")

    try:
        with ThreadPoolExecutor(max_workers=1) as executor:
            sa.event.listen(engine, "after_cursor_execute", interrupt)
            try:
                with pytest.raises(RuntimeError, match="interrupt writer"):
                    save(writer, 20)
            finally:
                sa.event.remove(engine, "after_cursor_execute", interrupt)
            assert observed[0].result(timeout=10) == [first]
            last = executor.submit(save, reader, 30).result(timeout=10)
            assert writer.list_versions(first) == [first, last]
    finally:
        engine.dispose()


def test_memory_interruption_restores_history_and_pointer():
    class Interrupted(dict):
        def __setitem__(self, key, record):
            super().__setitem__(key, record)
            raise KeyboardInterrupt

    store = InMemoryResultStore()
    first = save(store, 10)
    store._records = Interrupted(store._records)
    with pytest.raises(KeyboardInterrupt):
        save(store, 20)
    store._records = dict(store._records)
    assert store.list_versions(first) == [first]
    assert set(store._versions) == {first.version_id}
    assert store.fetch(replace(first, version_id=None)).value == 10
    last = save(store, 30)
    assert store.list_versions(first) == [first, last]


@pytest.mark.parametrize("option_engine", [False, True])
def test_autocommit_cannot_publish_an_orphan_version(tmp_path, option_engine):
    sa = pytest.importorskip("sqlalchemy")
    from pynbodyext.sql import SQLAlchemyResultStore

    url = f"sqlite:///{tmp_path / 'autocommit.sqlite'}"
    engine = (
        sa.create_engine(url).execution_options(isolation_level="AUTOCOMMIT")
        if option_engine else sa.create_engine(url, isolation_level="AUTOCOMMIT")
    )
    writer = SQLAlchemyResultStore(engine)
    reader = SQLAlchemyResultStore(url)
    first = save(writer, 10)
    seen = []

    def interrupt(conn, cursor, statement, parameters, context, many):
        if statement.startswith("INSERT INTO pynbodyext_result_versions"):
            seen.append(reader.list_versions(first))
            raise RuntimeError("interrupt publication")

    try:
        sa.event.listen(engine, "after_cursor_execute", interrupt)
        try:
            with pytest.raises(RuntimeError, match="interrupt publication"):
                save(writer, 20)
        finally:
            sa.event.remove(engine, "after_cursor_execute", interrupt)
        assert seen == [[first]]
        assert reader.list_versions(first) == [first]
        assert reader.fetch(replace(first, version_id=None)).value == 10
        last = save(writer, 30)
        assert reader.list_versions(first) == [first, last]
        with engine.connect() as conn:
            assert conn.connection.driver_connection.isolation_level is None
    finally:
        engine.dispose()
        reader.engine.dispose()


@pytest.mark.parametrize("second_adapter", [False, True])
def test_in_memory_sqlite_prevents_reentrant_checkout(second_adapter):
    sa = pytest.importorskip("sqlalchemy")
    from pynbodyext.sql import SQLAlchemyResultStore

    store = SQLAlchemyResultStore("sqlite://")
    reader = SQLAlchemyResultStore(store.engine.execution_options()) if second_adapter else store
    first = save(store, 10)
    events = []

    def inspect(conn, cursor, statement, parameters, context, many):
        if statement.startswith("INSERT INTO pynbodyext_result_versions"):
            with pytest.raises(RuntimeError, match="reentrant"):
                reader.list_refs()
            events.append(True)

    try:
        sa.event.listen(store.engine, "after_cursor_execute", inspect)
        try:
            second = save(store, 20)
        finally:
            sa.event.remove(store.engine, "after_cursor_execute", inspect)
        assert events == [True]
        assert reader.list_versions(first) == [first, second]
        assert reader.fetch(first).value == 10
        assert reader.fetch(second).value == reader.fetch(replace(first, version_id=None)).value == 20
    finally:
        store.engine.dispose()
