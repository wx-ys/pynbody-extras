"""A loader name cannot stand in for the rows of a partially loaded root."""

import numpy as np
import pynbody
import pytest
from test_database import write_snapshot

from pynbodyext import Database
from pynbodyext.calculate import ConfiguredSnapshotIdentity, EvalEngine, LogicalSnapshotIdentity, SampleTable
from pynbodyext.calculate.runtime.sim_identity import id_based_sim_identity
from pynbodyext.calculate.sample import _default_name
from pynbodyext.calculate.store import InMemoryResultStore
from pynbodyext.orm.loading import parse_input_identity
from pynbodyext.properties import ParamSum


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("configured", [False, True])
def test_partial_range_separates_results_and_views(tmp_path, reverse, configured):
    full = write_snapshot(tmp_path / "snap")
    logical = LogicalSnapshotIdentity("p", "run", "99", loader_id="partial")
    mapped = ConfiguredSnapshotIdentity({full.filename: logical})
    provider = mapped if configured else lambda sim: logical.signature()
    store = InMemoryResultStore()
    calc = ParamSum("mass")
    parts = [(pynbody.load(full.filename, take=take), expected) for take, expected in (([0, 1], 3), ([2, 3], 7))]
    if reverse:
        parts.reverse()
    addresses = set()
    for sim, expected in parts:
        sim.physical_units()
        first = calc.run(sim, store=store, sim_identity=provider)
        assert first.value.in_units("Msol") == expected and not first.from_store
        assert first.store_ref.sim_signature == mapped(sim)
        assert calc.run(sim, store=store, sim_identity=provider).from_store
        view = sim[[1]]
        assert parse_input_identity(mapped(view)).root_signature == mapped(sim)
        assert mapped(view) != mapped(sim)
        assert EvalEngine(sim_identity=provider).make_sim_signature(view) == mapped(view)
        assert calc.run(view, store=store, sim_identity=provider).value.in_units("Msol") == (expected + 1) / 2
        assert mapped(sim) != mapped(full)
        addresses.add(mapped(sim))
    assert len(addresses) == 2
    labels = SampleTable({"M": calc}, sim_identity=provider).compute([part for part, _ in parts])
    assert len({row.name for row in labels.rows}) == 2


def test_named_loader_must_restore_the_registered_range(tmp_path):
    full = write_snapshot(tmp_path / "snap")
    original = pynbody.load(full.filename, take=[0, 1])
    with Database(tmp_path / "db.sqlite") as db:
        db.bind_loader("take", lambda path: pynbody.load(path, take=[2, 3]))
        obj = db.register(original, simulation="s", snapshot="99", loader="take")
        with pytest.raises(ValueError, match="registered identity|selection"):
            obj.load()
        with pytest.raises(ValueError, match="registered identity|selection"):
            ParamSum("mass").run(obj, mode="refresh")


@pytest.mark.parametrize(
    "invalid", [("",), (None,), (True,), ("other", "rows", "bad"), ("other", "halo", False, "bad")]
)
def test_bad_logical_claim_rejected_before_any_use(invalid):
    sig = LogicalSnapshotIdentity("p", "s", "t").signature()[:-1] + invalid
    sim = pynbody.new(dm=2)
    for call in (
        lambda: parse_input_identity(sig),
        lambda: _default_name(sig, 0),
        lambda: EvalEngine(sim_identity=lambda source: sig).make_sim_signature(sim),
    ):
        with pytest.raises(ValueError):
            call()


def test_unknown_or_contradictory_ranges_do_not_grant_reuse(tmp_path):
    sim = write_snapshot(tmp_path / "snap")
    provider = ConfiguredSnapshotIdentity({sim.filename: LogicalSnapshotIdentity("p", "s", "t", loader_id="partial")})
    first = pynbody.load(sim.filename, take=[0, 1])
    second = pynbody.load(sim.filename, take=[2, 3])
    with pytest.raises(ValueError, match="selection|range"):
        EvalEngine(sim_identity=lambda source: provider(first)).make_sim_signature(second)
    with pytest.raises(ValueError, match="view"):
        EvalEngine(sim_identity=lambda source: provider(first[[1]])).make_sim_signature(first[[0]])
    sim.partial_load = True
    assert provider(sim) == id_based_sim_identity(sim)
    sim._load_control._ids = np.array([0, 1])
    assert provider(sim) == id_based_sim_identity(sim)
    first.incomplete_file_set = True
    assert provider(first) == id_based_sim_identity(first)
