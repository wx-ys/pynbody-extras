"""Only verified live inputs may supply a lookup key. Historical keys remain usable."""

import pynbody
import pytest
from pynbody.array import SimArray

from pynbodyext.calculate import RunOptions, SampleTable, SignatureCatalog
from pynbodyext.calculate.runtime.engine import EvalEngine
from pynbodyext.calculate.runtime.progress import NullProgressSink
from pynbodyext.calculate.store.base import InMemoryResultStore
from pynbodyext.properties import ParamSum


@pytest.mark.parametrize("change_at", ["identity", "progress"])
def test_engine_rejects_callback_drift_before_reuse_or_publication(change_at):
    sim = pynbody.new(star=2)
    sim["mass"] = SimArray([2.0, 8.0], "Msol")
    sim["pos"] = SimArray([[2.0, 0, 0], [16.0, 0, 0]], "kpc")
    calc = ParamSum("mass")
    calc.to_signature()
    store = InMemoryResultStore()

    def identity(sim):
        if change_at == "identity":
            calc.parameter = "x"
        return ("test", 1)

    class Progress(NullProgressSink):
        def on_run_start(self, event):
            if change_at == "progress":
                calc.parameter = "x"

    engine = EvalEngine(sim_identity=identity)
    with pytest.raises(ValueError, match="changed"):
        engine.run(calc, sim, RunOptions(progress=Progress()), store=store)
    result = engine.run(ParamSum("mass"), sim, store=store)
    assert not result.from_store and float(result.value.in_units("Msol")) == 10


@pytest.mark.parametrize("reverse", [True, False])
def test_sample_rejects_a_changed_column_before_key_aliasing(reverse):
    changed = ParamSum("mass")
    changed.parameter = "x"
    columns = [("x", changed), ("mass", ParamSum("mass"))]
    if reverse:
        columns.reverse()
    with pytest.raises(ValueError, match="changed"):
        SampleTable(dict(columns))


def test_catalog_validates_the_live_calculator_and_retains_explicit_history():
    calc = ParamSum("mass")
    history = calc.to_signature()
    calc.parameter = "x"
    catalog = SignatureCatalog()
    with pytest.raises(ValueError, match="changed"):
        catalog.add(calc, label="x")
    assert catalog.add(history, label="M") == history.hash
    assert catalog.calculator("M").parameter == "mass"
    assert history in catalog and ParamSum("mass") in catalog
    with pytest.raises(ValueError, match="changed"):
        _ = calc in catalog
