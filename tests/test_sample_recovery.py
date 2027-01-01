"""Recovery keeps each sample cell value and error consistent."""

from typing import ClassVar

import pynbody
import pytest

from pynbodyext.calculate import InMemoryResultStore, Param, Pipeline, PropertyBase, SampleTable


@PropertyBase.dataclass
class NullableReading(PropertyBase[float | None]):
    signature_name = "tests.recovery.NullableReading"

    def calculate(self, sim, params=None):
        if "reading" not in sim.properties:
            raise RuntimeError("missing instrument")
        return sim.properties["reading"]


@PropertyBase.dataclass
class Recoverable(PropertyBase[float]):
    signature_name = "tests.recovery.Recoverable"
    failing: ClassVar[bool] = True
    scale: Param[float] = 1.0

    def calculate(self, sim, params=None):
        if type(self).failing:
            raise RuntimeError("temporary failure")
        return 7.0 * self.scale


@pytest.fixture(autouse=True)
def reset_failure():
    Recoverable.failing = True
    yield
    Recoverable.failing = True


def identity(sim):
    return ("sim", "recovery-fixture")


@pytest.mark.parametrize("persist", [True, False])
def test_fill_preserves_null_after_external_refresh_and_round_trip(tmp_path, persist):
    sim = pynbody.new(1)
    sim.properties["reading"] = None
    store, calc = InMemoryResultStore(), NullableReading()
    table = SampleTable({"r": calc}, store=store if persist else None, sim_identity=identity)
    row = table.add(sim)
    pinned = row.refs.copy()
    assert bool(pinned) == persist
    if persist:
        assert store.fetch(pinned["r"]).value is None
    table.where(lambda _: True).save(tmp_path / "sample.json")
    loaded = SampleTable.load(tmp_path / "sample.json", store=store)
    sim.properties["reading"] = 8.0
    refreshed = calc.run(sim, store=store, sim_identity=identity, reuse=False)
    assert refreshed.value == 8.0 and refreshed.store_ref != pinned.get("r")
    loaded.fill_from_store()
    restored = loaded.rows[0]
    assert restored.values == {"r": None} and restored.refs == pinned
    assert restored.get("r", "absent") is None and loaded.missing() == []
    assert restored.get("absent", "fallback") == "fallback"
    table.add(sim, reuse=False)
    assert row["r"] == 8.0


def test_fill_recovers_failed_and_unattempted_cells_with_a_null():
    store, calc, sim = InMemoryResultStore(), NullableReading(), pynbody.new(1)
    table = SampleTable({"r": calc}, store=store, sim_identity=identity)
    row = table.add(sim, errors="record")
    assert row.get("r", "failed") == "failed" and table.missing() == [(row.name, "r")]
    sim.properties["reading"] = None
    saved = calc.run(sim, store=store, sim_identity=identity)
    recovered = table.fill_from_store()
    assembled = SampleTable.from_store(store, {"r": calc})
    for sample in (recovered, assembled):
        cell = sample.rows[0]
        assert cell.values == {"r": None} and cell.errors == {}
        assert cell.refs == {"r": saved.store_ref} and sample.missing() == []
        sample.store = UnavailableStore()
        sample.fill_from_store()  # No backend read for a completed cell.


@pytest.mark.parametrize("mode", ["collect", "collect_partial"])
@pytest.mark.parametrize("policy", ["record", "raise"])
def test_collected_failures_use_the_table_error_policy(mode, policy):
    sim = pynbody.new(1)
    sim.properties["reading"] = None
    calc = Pipeline({"valid": NullableReading(), "failed": Recoverable()}).options(errors=mode)
    table = SampleTable({"r": calc}, store=InMemoryResultStore(), sim_identity=identity)
    if policy == "raise":
        with pytest.raises(RuntimeError, match="temporary failure"):
            table.add(sim)
    else:
        table.add(sim, errors="record")
    row = table.rows[0]
    assert row["r"] is None and "temporary failure" in row.errors["r"]
    assert row.refs == {} and table.missing() == [(row.name, "r")]


def failed_table(store):
    sim = pynbody.new(1)
    calc = Recoverable()
    table = SampleTable({"value": calc, "missing": Recoverable(scale=2.0)}, store=store, sim_identity=identity)
    row = table.add(sim, errors="record")
    assert row.errors == {"value": "RuntimeError: temporary failure", "missing": "RuntimeError: temporary failure"}
    return sim, calc, table, row


def test_store_fill_clears_only_recovered_error():
    store = InMemoryResultStore()
    sim, calc, table, row = failed_table(store)
    Recoverable.failing = False
    calc.run(sim, store=store, sim_identity=identity)
    assert table.fill_from_store() is table
    assert row.values == {"value": 7.0, "missing": None}
    assert row.errors == {"missing": "RuntimeError: temporary failure"}
    assert table.missing() == [(row.name, "missing")]


def test_cache_miss_preserves_existing_errors():
    sim, calc, table, row = failed_table(InMemoryResultStore())
    previous_values, previous_errors = dict(row.values), dict(row.errors)
    table.fill_from_store()
    assert row.values == previous_values
    assert row.errors == previous_errors


def test_nonempty_cell_is_not_overwritten_or_cleared():
    store = InMemoryResultStore()
    sim, calc, table, row = failed_table(store)
    row.values["value"] = 9.0
    Recoverable.failing = False
    calc.run(sim, store=store, sim_identity=identity)
    previous_values, previous_errors = dict(row.values), dict(row.errors)
    table.fill_from_store()
    assert row.values == previous_values
    assert row.errors == previous_errors


class UnavailableStore(InMemoryResultStore):
    def get(self, **kwargs):
        raise OSError("backend unavailable")


def test_failed_backend_read_preserves_existing_errors():
    sim, calc, table, row = failed_table(InMemoryResultStore())
    table.store = UnavailableStore()
    previous_values, previous_errors = dict(row.values), dict(row.errors)
    with pytest.raises(OSError, match="backend unavailable"):
        table.fill_from_store()
    assert row.values == previous_values
    assert row.errors == previous_errors
