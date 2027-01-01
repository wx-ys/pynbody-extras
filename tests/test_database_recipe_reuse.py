"""A measured column keeps its identity across cached reads and new writes."""

from unittest.mock import Mock

import pytest
from sqlalchemy import event, inspect, select
from test_database import write_snapshot

from pynbodyext import Database
from pynbodyext.calculate import CalculatorSignature, Pipeline
from pynbodyext.database.models import RecipeOutput
from pynbodyext.database.result_queries import index_recipe
from pynbodyext.orm import Recipe, SelectionSpec
from pynbodyext.properties import ParamSum


@pytest.fixture
def sample(tmp_path):
    with Database(tmp_path / "db") as db:
        sim = write_snapshot(tmp_path / "snap")
        yield db, db.register(sim, simulation="box", snapshot="99")


@pytest.mark.parametrize("mode", ["auto", "refresh"])
@pytest.mark.parametrize("full", [False, True])
def test_editing_an_exported_recipe_cannot_read_or_replace_another_column(sample, mode, full):
    db, obj = sample
    mass = ParamSum("mass")
    original = mass.run(obj)
    position = ParamSum("x").run(obj)
    signature = mass.to_signature()
    with pytest.raises(ValueError, match="recipe"):
        signature.payload["init"]["parameter"] = "x"
    payload = signature.as_dict(full=full)["payload"]
    payload["init"]["parameter"] = "x"

    measured = mass.run(obj, mode=mode)
    current = ParamSum("x").run(obj)
    assert current.from_store and current.store_ref == position.store_ref
    assert float(current.value.in_units("kpc")) == 18
    assert measured.from_store == (mode == "auto")
    assert measured.store_ref.cache_key == original.store_ref.cache_key
    assert float(measured.value.in_units("Msol")) == 10
    assert obj.results[signature].store_ref == measured.store_ref
    assert db.results.where(calculator=mass).one().ref.record_ref == measured.store_ref


@pytest.mark.parametrize("requested", ["child", "full"])
def test_study_checks_the_live_record_request_for_each_column(sample, requested):
    db, obj = sample
    mass = ParamSum("mass")
    total = mass * 2
    cached = total.run(obj)
    detailed = mass.keep("part") * 2 if requested == "child" else total.options(default_record_policy="full")
    study = db.study(objects=[obj], calculations={"ordinary": total, "details": detailed})
    assert [cell.action for cell in study.plan()] == ["reuse", "compute"]
    table = study.run()
    assert table.cell(obj, "ordinary").from_store
    saved = table.cell(obj, "details")
    assert not saved.from_store and saved.ref.record_ref != cached.store_ref
    if requested == "child":
        assert float(db.fetch(saved.ref.record_ref).get("part").in_units("Msol")) == 10
    assert float(db.fetch(cached.store_ref).value.in_units("Msol")) == 20
    assert not total.run(obj, default_record_policy="full").from_store


def test_auto_execution_preserves_requested_child_records_and_pins(sample):
    db, obj = sample
    m = ParamSum("mass")
    saved = (m * 2).run(obj)
    assert (m * 2).run(obj).from_store
    measured = (m.keep("part") * 2).run(obj)
    assert not measured.from_store and float(measured.get("part").in_units("Msol")) == 10
    assert saved.store_ref.cache_key == measured.store_ref.cache_key
    assert saved.store_ref != measured.store_ref
    assert float(db.fetch(saved.store_ref).value.in_units("Msol")) == 20
    assert (m * 2).run(obj).from_store


def test_one_root_encoding_per_study_check_on_each_side_of_load(sample, monkeypatch):
    from pynbodyext.calculate.nodes import parameter_state
    from pynbodyext.database import study as study_module

    db, obj = sample
    pipeline = Pipeline({"mass": ParamSum("mass"), "x": ParamSum("x")})
    study = db.study(objects=[obj], calculations={"pair": pipeline})
    pipeline.to_signature()
    encode = Mock(wraps=study_module.calculator_to_signature)
    monkeypatch.setattr(study_module, "calculator_to_signature", encode)
    monkeypatch.setattr(parameter_state, "calculator_to_signature", encode)
    value = study.run(mode="manual").cell(obj, "pair").value
    assert float(value["mass"].in_units("Msol")) == 10
    assert float(value["x"].in_units("kpc")) == 18
    # Binding check, before and after loading, and the execution engine.
    assert sum(call.args[0] is pipeline for call in encode.call_args_list) <= 4


def test_study_reuses_its_checked_run_options_without_changing_defaults(sample, monkeypatch):
    db, obj = sample
    calculator = ParamSum("mass").options(errors="collect")
    study = db.study(objects=[obj], calculations={"mass": calculator})
    original = calculator.default_options.errors
    resolve = Mock(wraps=calculator._resolve_run_options)
    monkeypatch.setattr(calculator, "_resolve_run_options", resolve)
    assert float(study.run(mode="manual").cell(obj, "mass").value.in_units("Msol")) == 10
    assert calculator.default_options.errors == original
    # One preflight and one check after the loader returns.
    assert resolve.call_count == 2


def test_index_recipe_hashes_the_graph_once_for_all_outputs(sample, monkeypatch):
    db, _ = sample
    signature = Pipeline({str(i): ParamSum("mass") for i in range(8)}).to_signature()
    recipe = db._repo.register_recipe(signature)
    digest = Mock(wraps=CalculatorSignature.hash.fget)
    monkeypatch.setattr(CalculatorSignature, "hash", property(digest))
    with db._repo._registration() as session:
        index_recipe(session, signature)
        rows = list(session.scalars(select(RecipeOutput)))
    assert len(rows) == 9 and all(row.recipe_hash == recipe.hash for row in rows)
    assert digest.call_count <= 1


@pytest.mark.parametrize("mode", ["auto", "refresh"])
def test_registered_recipe_is_not_reloaded_in_the_same_transaction(sample, mode):
    db, obj = sample
    calc = ParamSum("mass")
    calc.run(obj)
    reads = []

    @event.listens_for(db._engine, "before_cursor_execute")
    def observe(conn, cursor, statement, parameters, context, executemany):
        if statement.startswith("SELECT") and f"FROM {Recipe.__tablename__} " in statement:
            reads.append(conn.get_transaction())

    assert calc.run(obj, mode=mode).from_store == (mode == "auto")
    assert reads and len(reads) == len(set(reads))


def test_database_view_run_does_not_list_all_locations_while_staging(sample, monkeypatch):
    db, obj = sample
    view = obj.load()[[2, 0]]
    calc = ParamSum("mass")
    stored = calc.run(view, database=db)
    begin = db._repo._begin_run_in
    reads = []

    def watch(session, *args, **kwargs):
        @event.listens_for(session, "do_orm_execute")
        def observe(state):
            if state.is_relationship_load and "locations" in str(state.loader_strategy_path):
                reads.append(str(state.loader_strategy_path))

        return begin(session, *args, **kwargs)

    monkeypatch.setattr(db._repo, "_begin_run_in", watch)
    assert calc.run(view, database=db).store_ref == stored.store_ref
    assert not reads


@pytest.mark.parametrize("selection", [False, True])
def test_begin_run_returns_committed_relationships_without_an_extra_read(sample, monkeypatch, selection):
    db, obj = sample
    repo = db._repo
    calculator = ParamSum("mass")
    recipe = repo.register_recipe(calculator.to_signature())
    root = repo.load_input(obj.input_id)
    chosen = repo.register_selection(root, SelectionSpec.indices([2, 0])) if selection else None
    lookup = Mock(wraps=repo.get_run)
    monkeypatch.setattr(repo, "get_run", lookup)
    run = repo.begin_run(
        chosen.view_input_id if chosen else obj.input_id,
        recipe.hash,
        store_name="default",
        input_location_id=root.location.id,
        selection_id=chosen.id if chosen else None,
    )
    assert inspect(run).detached and not inspect(run).unloaded
    assert run.status == "running" and run.result_link is None
    assert run.reused is run.finished_at is run.error_type is run.error_message is None
    assert run.input.timestep.simulation.logical_id == "box"
    assert run.input_location.uri == root.location.uri
    assert run.recipe.hash == recipe.hash
    if chosen:
        assert run.selection.root_input.locations[0].id == root.location.id
        assert run.selection.view_input.id == chosen.view_input_id
    else:
        assert run.selection is None and run.input.parent is None
    lookup.assert_not_called()
    assert repo.get_run(run.id).status == "running"
