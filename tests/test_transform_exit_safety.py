"""The next measurement must see the entry frame, even after a failed calculation or callback."""

import numpy as np
import pynbody
import pytest

from pynbodyext.calculate import Bin1D, NullProgressSink, Pipeline, PostprocessorBase
from pynbodyext.calculate.store import InMemoryResultStore
from pynbodyext.filters import Sphere
from pynbodyext.properties import ParamSum
from pynbodyext.transforms import ShiftPosTo


def stars(x):
    sim = pynbody.new(star=len(x))
    sim["pos"][:] = 0.0
    sim["x"][:] = x
    sim["mass"][:] = x
    sim["pos"].units = "kpc"
    sim["mass"].units = "Msol"
    return sim


@PostprocessorBase.dataclass
class PickMeasurement(PostprocessorBase):
    def process(self, value):
        return value[1]


@pytest.mark.parametrize("route", ["full", "batch", "sibling"])
@pytest.mark.parametrize("field", ["x", "missing"])
def test_standalone_combination_releases_owned_handle(field, route):
    sim = stars([1, 2, 4])
    probe = PickMeasurement(source=ShiftPosTo(np.array([1.0, 0.0, 0.0])) & ParamSum(field))
    query = probe + ParamSum("x") if route == "sibling" else probe

    def measure():
        if route == "batch":
            with query.batch() as run:
                return run(sim)
        return query(sim)

    if field == "missing":
        with pytest.raises(KeyError):
            measure()
    else:
        assert float(measure().in_units("kpc")) == (11 if route == "sibling" else 4)
    assert sim.current_transformation() is None
    assert float(ParamSum("x")(sim).in_units("kpc")) == 7


@pytest.mark.parametrize("field", ["x", "missing"])
def test_per_bin_transform_restores_before_sibling_and_independent_save(field):
    sim = stars([1, 3])
    store = InMemoryResultStore()
    shift = ShiftPosTo(np.array([1.0, 0.0, 0.0]))
    # The scalar query acquires its transform through a nested dependency.
    query = PickMeasurement(source=shift & ParamSum(field))
    grid = Bin1D("x", vmin=0, vmax=4, nbins=2).with_active([query])
    aperture = ParamSum("mass").filter(Sphere(2.5))
    result = Pipeline({"profile": grid, "mass": aperture}).run(sim, store=store, errors="collect_partial")

    if field == "missing":
        assert not result.ok and result.errors[0].error_type == "KeyError"
        assert result.store_ref is None and not store.list_refs()
    else:
        assert result.ok
        np.testing.assert_array_equal(result.value["profile"][query].in_units("kpc"), [0, 2])
    assert sim.current_transformation() is None
    np.testing.assert_array_equal(sim["x"], [1, 3])
    assert float(result.value["mass"].in_units("Msol")) == 1

    saved = aperture.run(sim, store=store)
    hit = aperture.run(sim, store=store, cache=False)
    assert hit.from_store and hit.store_ref == saved.store_ref
    assert float(hit.value.in_units("Msol")) == 1


class Disconnect(NullProgressSink):
    def __init__(self, when):
        self.when = when
        self.called = False

    def on_phase_start(self, event):
        if self.when == "start" and event.phase == "revert":
            self.called = True
            raise OSError("monitor offline")

    def on_phase_end(self, event):
        if self.when == "end" and event.phase == "revert":
            self.called = True
            raise OSError("monitor offline")


@pytest.mark.parametrize("when", ["start", "end"])
@pytest.mark.parametrize("field", ["x", "missing"])
def test_revert_monitor_cannot_block_restoration_or_mask_measurement_error(when, field):
    sim = stars([1, 2, 4])
    store = InMemoryResultStore()
    monitor = Disconnect(when)
    shifted = ParamSum(field).transform(ShiftPosTo(np.array([1.0, 0.0, 0.0])))
    pipeline = Pipeline({"shifted": shifted, "native": ParamSum("x")})
    result = pipeline.run(sim, store=store, errors="collect_partial", progress=monitor)

    assert monitor.called and not result.ok
    assert result.errors[0].error_type == ("KeyError" if field == "missing" else "OSError")
    assert result.store_ref is None and not store.list_refs()
    assert sim.current_transformation() is None
    np.testing.assert_array_equal(sim["x"], [1, 2, 4])
    assert float(result.value["native"].in_units("kpc")) == 7
    assert float(ParamSum("x")(sim).in_units("kpc")) == 7


def test_failed_monitor_and_cleanup_stop_partial_pipeline():
    attempted = []

    class BrokenShift(ShiftPosTo):
        def cleanup(self, ctx, handle):
            attempted.append(handle)
            raise ValueError("cannot undo translation")

    sim = stars([1, 2, 4])
    store = InMemoryResultStore()
    monitor = Disconnect("start")
    shifted = ParamSum("x").transform(BrokenShift(np.array([1.0, 0.0, 0.0])))
    pipeline = Pipeline({"shifted": shifted, "native": ParamSum("x")})
    try:
        result = pipeline.run(sim, store=store, errors="collect_partial", progress=monitor)
        assert monitor.called and attempted
        assert not result.ok and result.value is None and "native" not in result.named
        assert result.store_ref is None and not store.list_refs()
    finally:
        if (handle := sim.current_transformation()) is not None:
            handle.revert()


@pytest.mark.parametrize("retry", [False, True])
def test_extension_cannot_supply_values_after_catching_cleanup_failure(retry):
    from pynbodyext.calculate import CalculatorBase

    class BrokenShift(ShiftPosTo):
        def cleanup(self, ctx, handle):
            raise RuntimeError("cannot restore")

    seen = []

    class Catch(CalculatorBase):
        def declared_dependencies(self):
            return [broken, followup]

        def execute(self, ctx, input):
            try:
                return ctx.public_value(broken, input)
            except RuntimeError:
                if retry:
                    seen.append(ctx.public_value(followup, input))
                return 0

    sim = stars([1, 2, 4])
    store = InMemoryResultStore()
    broken = ParamSum("x").transform(BrokenShift(np.array([1.0, 0.0, 0.0])))
    followup = ParamSum("x")
    try:
        result = Pipeline({"caught": Catch(), "later": followup}).run(sim, store=store, errors="collect_partial")
        assert not seen
        assert not result.ok and result.value is None and "later" not in result.named
        assert result.errors[0].message == "cannot restore"
        assert result.store_ref is None and not store.list_refs()
    finally:
        if (handle := sim.current_transformation()) is not None:
            handle.revert()
