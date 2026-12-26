"""Repeated metadata registration should need only one validated read per key."""

from contextlib import contextmanager
from functools import partial

import pytest

sa = pytest.importorskip("sqlalchemy")

from pynbodyext.calculate import LogicalSnapshotIdentity
from pynbodyext.orm import AnalysisRepository, DataObject, Recipe
from pynbodyext.properties import ParamSum


@pytest.fixture
def repo(metadata_url):
    engine = sa.create_engine(metadata_url, connect_args={"timeout": 0})
    try:
        yield AnalysisRepository(engine, create=False, allow_path_inputs=True)
    finally:
        engine.dispose()


@pytest.mark.parametrize("logical", [True, False])
def test_existing_keys_use_one_read_each_while_another_connection_holds_the_writer(repo, logical, tmp_path):
    path = str(tmp_path / "snap")
    root = LogicalSnapshotIdentity("project", "box", "1").signature() if logical else ("sim", path)
    view = (*root, "halo", 4, "0123456789abcdef")
    signature = ParamSum("mass").to_signature()
    child = repo.register_input(view, location=path)
    recipe = repo.register_recipe(signature)

    statements = []
    with repo.engine.connect() as writer:
        writer.exec_driver_sql("BEGIN IMMEDIATE")

        @sa.event.listens_for(repo.engine, "before_cursor_execute")
        def observe(conn, cursor, statement, *_):
            statements.append(statement.split()[0])

        assert repo.register_input(root, location=path).id == child.parent_id
        assert repo.register_input(view, location=path).id == child.id
        assert repo.register_input(view).id == child.id
        assert repo.register_recipe(signature).hash == recipe.hash
    assert statements == ["SELECT"] * 4


def test_existing_path_checks_policy_and_rejects_a_dangling_timestep(repo, tmp_path):
    path = ("sim", str(tmp_path / "particles"))
    root = repo.register_input(path)
    logical_only = AnalysisRepository(repo.engine, create=False)
    with pytest.raises(ValueError, match="allow_path_inputs"):
        logical_only.register_input(path)
    with pytest.raises(ValueError, match="location"):
        repo.register_input(path, location=" ")

    with repo.engine.begin() as conn:
        conn.exec_driver_sql("PRAGMA foreign_keys=OFF")
        conn.execute(sa.update(DataObject).where(DataObject.id == root.id).values(timestep_id=999))
    with pytest.raises(ValueError, match="hierarchy"):
        repo.register_input(path)


def test_repeated_registration_revalidates_stored_view_parent_and_recipe(repo):
    root = LogicalSnapshotIdentity("project", "box", "1").signature()
    view = (*root, "subset", "0123456789abcdef")
    child = repo.register_input(view)
    signature = ParamSum("mass").to_signature()
    recipe = repo.register_recipe(signature)
    with repo.session() as session, session.begin():
        session.get(DataObject, child.parent_id).kind = "halo"
        session.get(Recipe, recipe.hash).signature_text = ParamSum("pos").to_signature().to_json()
    with pytest.raises(ValueError, match="parent|identity"):
        repo.register_input(view)
    with pytest.raises(ValueError, match="stored recipe"):
        repo.register_recipe(signature)


def test_first_registration_and_new_location_recheck_under_reservation(repo, monkeypatch):
    """A peer wins after each read miss, before this writer reserves SQLite."""
    peer = AnalysisRepository(repo.engine, create=False)
    reserve = repo._registration

    @contextmanager
    def after_peer():
        peer_write()
        with reserve() as session:
            yield session

    monkeypatch.setattr(repo, "_registration", after_peer)
    root = LogicalSnapshotIdentity("project", "box", "1").signature()
    view = (*root, "subset", "0123456789abcdef")
    for uri in ("original", "replica"):
        peer_write = partial(peer.register_input, view, location=uri)
        child = repo.register_input(view, location=uri)
    assert {loc.uri for loc in repo.get_input(child.parent_id).locations} == {"original", "replica"}
    signature = ParamSum("mass").to_signature()
    peer_write = partial(peer.register_recipe, signature)
    assert repo.register_recipe(signature).hash == signature.hash


def test_recipe_cannot_change_while_waiting_for_first_registration(repo, monkeypatch):
    signature = ParamSum("mass").to_signature()
    reserve = repo._registration
    changed = ParamSum("pos").to_signature().to_json()

    @contextmanager
    def after_change():
        with reserve() as session, monkeypatch.context() as patch:
            patch.setattr(type(signature), "to_json", lambda self: changed)
            yield session

    monkeypatch.setattr(repo, "_registration", after_change)
    with pytest.raises(ValueError, match="recipe changed during registration"):
        repo.register_recipe(signature)
    with repo.session() as session:
        assert session.scalar(sa.select(Recipe)) is None
