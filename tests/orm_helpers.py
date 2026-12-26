"""Function-scoped repositories and SQL failures for ORM integration tests."""

from contextlib import contextmanager

import pytest
from sqlalchemy import event

from pynbodyext import orm
from pynbodyext.sql import SQLAlchemyResultStore


@contextmanager
def fail_statement(engine, prefix, error):
    """Remove the listener even when a simulated metadata write fails."""

    def raise_on_match(conn, cursor, statement, parameters, context, executemany):
        if statement.startswith(prefix):
            raise error

    event.listen(engine, "before_cursor_execute", raise_on_match)
    try:
        yield
    finally:
        event.remove(engine, "before_cursor_execute", raise_on_match)


@pytest.fixture(name="repositories")
def orm_repositories(tmp_path, metadata_url, payload_url):
    store = SQLAlchemyResultStore(payload_url, create=False)
    repos = []

    def make(loaders=None):
        repo = orm.AnalysisRepository(metadata_url, stores={"results": store}, loaders=loaders, create=False)
        repos.append(repo)
        return repo

    yield make, tmp_path / "snap", store
    for repo in repos:
        repo.engine.dispose()
    store.engine.dispose()
