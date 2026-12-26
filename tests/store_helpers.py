"""Shared persistence fixtures and first-open checks."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from pynbodyext.calculate.store import InMemoryResultStore


@pytest.fixture(params=["memory", "sqlite"], name="store")
def version_store(request, tmp_path):
    if request.param == "memory":
        yield InMemoryResultStore()
    else:
        pytest.importorskip("sqlalchemy")
        from pynbodyext.sql import SQLAlchemyResultStore

        adapter = SQLAlchemyResultStore(f"sqlite:///{tmp_path / 'store.sqlite'}")
        try:
            yield adapter
        finally:
            adapter.engine.dispose()


def check_concurrent_first_open(target):
    """Concurrent creators and a read-only opener must agree on one database ID."""
    from pynbodyext import Database

    barrier = Barrier(3)

    def open_database(_):
        barrier.wait(timeout=15)
        with Database(target) as db:
            return db.database_id

    with ThreadPoolExecutor(max_workers=3) as pool:
        ids = set(pool.map(open_database, range(3)))
    with Database(target, read_only=True) as db:
        assert ids == {db.database_id}
