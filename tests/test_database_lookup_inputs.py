"""Live selectors and original snapshot addresses must agree across database entry points."""

import numpy as np
import pynbody
import pytest
from sqlalchemy import event
from test_database import write_snapshot

from pynbodyext import Database
from pynbodyext.calculate import ConfiguredSnapshotIdentity, LogicalSnapshotIdentity, Pipeline, Scope
from pynbodyext.filters import Sphere
from pynbodyext.orm import AnalysisRepository, JobSpec, SelectionSpec
from pynbodyext.properties import ParamSum
from pynbodyext.sql import SQLAlchemyResultStore
from pynbodyext.transforms import ShiftPosTo


def test_recipe_helpers_accept_direct_selectors_as_well_as_frozen_queries():
    from pynbodyext.database import recipe_queries

    selection = Sphere("7 kpc")
    transform = ShiftPosTo(np.array([1.0, 0, 0]))
    filt = selection.to_signature().payload
    step = transform.to_signature().payload
    assert recipe_queries.matches_calculator(filt, selector=selection)
    assert recipe_queries.matches_transforms([step], selector=transform)
    assert recipe_queries.matches_scope([{"filter": filt}], selector=Scope(filter=selection))
    selection.radius = "10 kpc"
    with pytest.raises(ValueError, match="changed"):
        recipe_queries.matches_scope([{"filter": filt}], selector=Scope(filter=selection))


@pytest.fixture
def sample(tmp_path):
    sim = write_snapshot(tmp_path / "snap")
    with Database(tmp_path / "db") as db:
        obj = db.register(sim, simulation="box", snapshot="99")
        yield db, obj, sim


@pytest.mark.parametrize("lookup", ["index", "where"])
def test_live_lookup_rejects_drift_but_explicit_historical_keys_still_work(sample, lookup):
    db, obj, _ = sample
    calc = ParamSum("mass")
    saved = calc.run(obj)
    original = calc.to_signature()
    key = calc.signature_key
    calc.parameter = "x"
    with pytest.raises(ValueError, match="changed"):
        if lookup == "index":
            obj.results[calc]
        else:
            db.results.where(calculator=calc)
    assert obj.results[original].store_ref == db.results.where(calculator=key).one().ref.record_ref == saved.store_ref
    assert float(db.fetch(saved.store_ref).value.in_units("Msol")) == 10


@pytest.mark.parametrize("lookup", ["index", "register", "member", "hit", "filter", "scope", "uses"])
def test_member_and_output_lookups_reject_changed_filter(sample, lookup):
    db, obj, _ = sample
    sphere = Sphere("7 kpc")
    ParamSum("mass").filter(sphere).run(obj)
    previous = sphere.to_signature()
    hit = db.results.where(filter=previous).one()
    sphere.radius = "20 kpc"
    calls = {
        "index": lambda: obj.members[sphere],
        "register": lambda: obj.members.register(sphere),
        "member": lambda: obj.members.where(filter=sphere),
        "hit": lambda: hit.members.where(filter=sphere),
        "filter": lambda: db.results.where(filter=sphere),
        "scope": lambda: db.results.where(scope=Scope(filter=sphere)),
        "uses": lambda: db.results.where(uses=sphere),
    }
    with pytest.raises(ValueError, match="changed"):
        calls[lookup]()
    assert db.results.where(filter=previous).one().ref == hit.ref
    assert len(obj.members[Sphere("7 kpc")].load()) == 1
    assert len(obj.members.register(Sphere("20 kpc")).load()) == 4


@pytest.mark.parametrize("lookup", ["scope", "transform", "member", "no_matches"])
def test_transform_selector_validated_before_matching(sample, lookup):
    db, obj, _ = sample
    center = ShiftPosTo(np.array([1.0, 0, 0]))
    ParamSum("mass").filter(Sphere("7 kpc")).transform(center).run(obj)
    center.mode = np.zeros(3)
    with pytest.raises(ValueError, match="changed"):
        if lookup == "member":
            obj.members.where(transform=center)
        elif lookup == "scope":
            db.results.where(scope=Scope(transform=center))
        elif lookup == "transform":
            db.results.where(transform=(center,))
        else:
            db.results.where(output=("absent",), transform=center)


def test_one_validation_per_query_across_many_outputs(sample, monkeypatch):
    db, obj, _ = sample
    sphere = Sphere("7 kpc")
    pipeline = Pipeline({str(i): ParamSum("mass").filter(sphere) for i in range(8)})
    pipeline.run(obj)
    calls = []
    check = Sphere._checked_signature

    def count(self):
        calls.append(self)
        return check(self)

    monkeypatch.setattr(Sphere, "_checked_signature", count)
    assert len(db.results.where(filter=sphere)) == 8
    assert calls == [sphere]


@pytest.fixture
def repository(tmp_path):
    sim = write_snapshot(tmp_path / "snapshot")
    store = SQLAlchemyResultStore(f"sqlite:///{tmp_path / 'payload.sqlite'}")
    repo = AnalysisRepository(f"sqlite:///{tmp_path / 'metadata.sqlite'}", stores={"results": store})
    try:
        yield repo, store, sim
    finally:
        repo.engine.dispose()
        store.engine.dispose()


def test_registered_and_measured_snapshot_share_one_revision(repository):
    repo, store, sim = repository
    calls = []

    def revision(source):
        calls.append(source)
        return LogicalSnapshotIdentity("p", "s", str(len(calls))).signature()

    recorded = repo.run(ParamSum("mass"), sim, sim_identity=revision, store_name="results")
    assert calls == [sim]
    assert recorded.run.status == "succeeded"
    (ref,) = store.list_refs()
    assert ref.sim_signature == recorded.result.provenance.sim_signature == tuple(recorded.run.input.signature)
    # Listing returns a current address. The Run links its immutable version.
    assert ref.cache_key == recorded.result.store_ref.cache_key
    assert repo.fetch_result(recorded.run.id).store_ref == recorded.result.store_ref


def test_partial_orm_input_rejected_before_run_or_persistent_writes(repository):
    repo, store, sim = repository
    part = pynbody.load(sim.filename, take=[0, 1])
    part.physical_units()
    default = LogicalSnapshotIdentity("p", "s", "99")
    with pytest.raises(ValueError, match="stable"):
        repo.run(ParamSum("mass"), part, sim_identity=lambda obj: default.signature(), store_name="results")
    assert not repo.runs() and not store.list_refs()
    custom = LogicalSnapshotIdentity("p", "s", "99", loader_id="take-two")
    provider = ConfiguredSnapshotIdentity({sim.filename: custom})
    view = part[[1]]
    recorded = repo.run(ParamSum("mass"), view, sim_identity=provider, store_name="results")
    assert recorded.result.store_ref.sim_signature == provider(view) != provider(part)
    assert recorded.result._save_input.root_signature == provider(part) != custom.signature()


@pytest.mark.parametrize("partial", [False, True])
def test_nested_view_uses_registered_parent_revision_for_provenance(repository, partial):
    repo, _, sim = repository
    if partial:
        sim = pynbody.load(sim.filename, take=[0, 1, 2])
        sim.physical_units()
    view = sim[[0, 1, 2]][[2, 0]]
    calls = []

    def provider(source):
        calls.append(source)
        identity = LogicalSnapshotIdentity("p", "s", str(len(calls)), loader_id="take-three" if partial else "default")
        return ConfiguredSnapshotIdentity({sim.filename: identity})(source)

    recorded = repo.run(ParamSum("mass"), view, sim_identity=provider, store_name="results")
    desc = recorded.result._save_input
    assert desc.signature == recorded.run.input.signature == recorded.result.store_ref.sim_signature
    assert desc.root_signature == recorded.run.input.parent.signature
    assert desc.indices == (2, 0) and calls == [view]


@pytest.mark.parametrize("entry", ["run", "job", "selection"])
def test_orm_checks_before_registering_live_recipe(repository, entry):
    repo, store, sim = repository
    calc = Sphere("7 kpc") if entry == "selection" else ParamSum("mass")
    calc.to_signature()
    if entry == "selection":
        calc.radius = "20 kpc"
    else:
        calc.parameter = "x"
    with pytest.raises(ValueError, match="changed"):
        if entry == "selection":
            SelectionSpec.filter(calc)
        elif entry == "job":
            JobSpec.from_calculator(calc, 1, store_name="results")
        else:
            identity = LogicalSnapshotIdentity("p", "s", "99")
            repo.run(calc, sim, sim_identity=lambda obj: identity.signature(), store_name="results")
    assert not repo.runs() and not store.list_refs()


@pytest.mark.parametrize("mode", ["manual", "refresh"])
def test_live_database_execution_captures_input_once(sample, monkeypatch, mode):
    db, _, sim = sample
    provider = db._provider(sim)
    calls = []

    def count(obj):
        calls.append(obj)
        return provider(obj)

    monkeypatch.setattr(db, "_provider", lambda obj: count)
    result = ParamSum("mass").run(sim, database=db, mode=mode)
    assert calls == [sim]
    assert result._save_input.signature == result.provenance.sim_signature


def test_orm_fetch_reads_one_immutable_version_once(repository):
    repo, store, sim = repository
    identity = LogicalSnapshotIdentity("p", "s", "99")
    recorded = repo.run(ParamSum("mass"), sim, sim_identity=lambda obj: identity.signature(), store_name="results")
    reads = []

    @event.listens_for(store.engine, "before_cursor_execute")
    def count_reads(conn, cursor, statement, parameters, context, executemany):
        if statement.lstrip().upper().startswith("SELECT"):
            reads.append(parameters)

    result = repo.fetch_result(recorded.run.id)
    assert result.store_ref == recorded.result.store_ref
    assert float(result.value.in_units("Msol")) == 10
    assert len(reads) == 1


@pytest.mark.parametrize("mode", ["manual", "refresh", "auto"])
def test_study_prepares_column_once_and_rechecks_live_bindings_across_loads(sample, tmp_path, monkeypatch, mode):
    from pynbodyext.database import study as study_module

    db, obj, _ = sample
    second = db.register(write_snapshot(tmp_path / "later" / "snap"), simulation="box", snapshot="100")
    objects = (obj, second)
    study = db.study(objects=objects, calculations={"mass": ParamSum("mass")})
    checks = []
    loads = []
    prepare = db._repo._prepare_load
    verify = study_module._verify_signature

    def record_check(*args, **kwargs):
        checks.append(args[-1])
        return verify(*args, **kwargs)

    def record_load(*args, **kwargs):
        loads.append(args[0])
        return prepare(*args, **kwargs)

    monkeypatch.setattr(study_module, "_verify_signature", record_check)
    monkeypatch.setattr(db._repo, "_prepare_load", record_load)
    table = study.run(mode=mode)
    assert [float(table.cell(row, "mass").value.in_units("Msol")) for row in objects] == [10, 10]
    # Whole-request binding validation, then per-cell checks around user code.
    assert len(checks) <= 1 + 2 * len(objects)
    # One preflight per root and one actual load per cell.
    assert len(loads) <= 2 * len(objects)


def test_frozen_column_is_planned_once_across_multiple_roots(sample, tmp_path, monkeypatch):
    from pynbodyext.database import study as study_module

    db, obj, _ = sample
    second = db.register(write_snapshot(tmp_path / "later" / "snap"), simulation="box", snapshot="100")
    study = db.study(objects=[obj, second], calculations={"mass": ParamSum("mass").to_signature()})
    check = study_module.validate_recipe_types
    checked = []

    def count(signature):
        checked.append(signature)
        return check(signature)

    monkeypatch.setattr(study_module, "validate_recipe_types", count)
    assert [cell.action for cell in study.plan()] == ["compute", "compute"]
    assert len(checked) == 1


def test_disappearing_study_pointer_still_checks_and_builds_recipe_on_demand(sample, monkeypatch):
    db, obj, _ = sample
    calc = ParamSum("mass")
    ref = calc.run(obj).store_ref
    study = db.study(objects=[obj], calculations={"mass": calc.to_signature()})
    read = db._read_version

    def invalidate_after_preflight(*args):
        record = read(*args)
        db._store.delete(ref)
        return record

    monkeypatch.setattr(db, "_read_version", invalidate_after_preflight)
    cell = study.run().cell(obj, "mass")
    assert not cell.from_store and cell.ref.record_ref != ref
    assert float(cell.value.in_units("Msol")) == 10
