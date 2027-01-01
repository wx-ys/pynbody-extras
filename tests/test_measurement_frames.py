"""Independent measurements must see the same entry frame after every exit."""

import numpy as np
import pynbody
import pytest

from pynbodyext.calculate import NullProgressSink, PostprocessorBase, PropertyBase
from pynbodyext.properties import ParamSum
from pynbodyext.transforms import ShiftPosTo


def snapshot():
    sim = pynbody.new(3)
    sim["x"] = [1.0, 2.0, 4.0]
    sim["pos"].units = "kpc"
    return sim


def shift():
    return ShiftPosTo(np.array([1.0, 0.0, 0.0]))


def check_entry(sim):
    assert sim.current_transformation() is None
    np.testing.assert_array_equal(sim["x"], [1, 2, 4])
    assert float(ParamSum("x")(sim).in_units("kpc")) == 7


@pytest.mark.parametrize("cache", [False, True])
@pytest.mark.parametrize("observe", [False, True])
@pytest.mark.parametrize("route", ["full", "value", "batch"])
def test_operands_borrow_their_own_frame(cache, observe, route):
    original = ParamSum("x")
    shifted = original.transform(shift(), revert=True)
    options = {"cache": cache, "observe": observe}
    for expression, expected in [(shifted + original, 11), (original + shifted, 11), (shifted - shifted, 0)]:
        sim = snapshot()
        if route == "batch":
            with expression.batch(**options) as measure:
                value = measure(sim)
        elif route == "full":
            value = expression.run(sim, **options).value
        else:
            value = expression(sim, **options)
        assert float(value.in_units("kpc")) == expected
        check_entry(sim)


@PropertyBase.dataclass
class FailMeasurement(PropertyBase):
    def calculate(self, sim, params=None):
        raise RuntimeError("bad measurement")


@PostprocessorBase.dataclass
class FailProcess(PostprocessorBase):
    def process(self, value):
        raise RuntimeError("bad processor")


@pytest.mark.parametrize("role", ["property", "source", "both"])
def test_nested_measurement_failure_restores_entry(role):
    sim = snapshot()
    if role == "property":
        calc = FailMeasurement().transform(shift())
    else:
        calc = FailProcess(source=ParamSum("x").transform(shift()))
        if role == "both":
            calc = calc.transform(shift())
    with pytest.raises(RuntimeError, match="bad "):
        calc.run(sim)
    check_entry(sim)


class InterruptedShift(ShiftPosTo):
    def prepare_params(self, sim, values):
        raise KeyboardInterrupt


@pytest.mark.parametrize("bare", [True, False])
def test_interrupt_unwinds_partial_chain(bare):
    sim = snapshot()
    chain = shift().then(InterruptedShift(np.array([1.0, 0.0, 0.0])))
    calc = chain if bare else ParamSum("x").transform(chain)
    with pytest.raises(KeyboardInterrupt):
        calc.run(sim)
    check_entry(sim)


@pytest.mark.parametrize("event", ["on_phase_end", "on_node_end", "on_run_end"])
def test_failed_direct_handle_delivery_rolls_back(event):
    sim = snapshot()

    class BrokenMonitor(NullProgressSink):
        def disconnect(self, info):
            if getattr(info, "phase", "calculate") == "calculate":
                raise OSError("delivery failed")

    setattr(BrokenMonitor, event, BrokenMonitor.disconnect)
    with pytest.raises(OSError, match="delivery failed"):
        shift().run(sim, progress=BrokenMonitor())
    check_entry(sim)


def test_batch_bare_transform_interrupt_restores_previous_step():
    sim = snapshot()
    chain = shift().then(InterruptedShift(np.array([1.0, 0.0, 0.0])))
    with chain.batch() as measure, pytest.raises(KeyboardInterrupt):
        measure(sim)
    check_entry(sim)


@pytest.mark.parametrize("event", ["on_phase_end", "on_node_end", "on_run_end"])
def test_monitor_failure_during_unwind_preserves_primary_failure(event):
    sim = snapshot()

    class BrokenMonitor(NullProgressSink):
        def disconnect(self, info):
            if info.status == "error":
                raise OSError("secondary failure")

    setattr(BrokenMonitor, event, BrokenMonitor.disconnect)
    with pytest.raises(RuntimeError, match="bad measurement") as caught:
        FailMeasurement().transform(shift()).run(sim, progress=BrokenMonitor())
    assert any("secondary failure" in note for note in caught.value.__notes__)
    check_entry(sim)


@pytest.mark.parametrize("batch", [False, True])
def test_partial_direct_chain_preserves_explicit_retention(batch):
    from pynbodyext.transforms import AlignVec

    sim = snapshot()
    chain = shift().revert(False).then(shift()).then(AlignVec([0.0, 0.0, 0.0]))
    with pytest.raises(ValueError, match="zero"):
        if batch:
            with chain.batch() as run:
                run(sim)
        else:
            chain(sim)
    np.testing.assert_array_equal(sim["x"], [0, 1, 3])
    sim.current_transformation().revert()
    check_entry(sim)


@pytest.mark.parametrize("errors", ["collect", "collect_partial"])
def test_direct_cleanup_failure_preserves_collected_error(errors):
    sim = snapshot()
    attempts = []

    class BrokenShift(ShiftPosTo):
        def cleanup(self, ctx, handle):
            attempts.append(handle)
            raise RuntimeError("bad cleanup")

    class BrokenMonitor(NullProgressSink):
        def on_phase_end(self, event):
            if event.phase == "calculate":
                raise OSError("delivery failed")

    try:
        result = BrokenShift(np.array([1.0, 0.0, 0.0])).run(sim, progress=BrokenMonitor(), errors=errors)
        assert not result.ok and result.value is None
        assert result.errors[0].message == "delivery failed"
        assert len(attempts) == 1
        assert any("bad cleanup" in event.message for event in result.diagnostics.logs())
    finally:
        if (handle := sim.current_transformation()) is not None:
            handle.revert()


@pytest.mark.parametrize("retain", ["scope", "steps", "chain"])
def test_standalone_retained_chain_keeps_first_target(retain):
    from pynbodyext.calculate import CombinedCalculator
    from pynbodyext.filters import Sphere

    sim = snapshot()
    first = ShiftPosTo(np.array([1.0, 0.0, 0.0]), move_all=False)
    second = ShiftPosTo(np.array([2.0, 0.0, 0.0]), move_all=True)
    measure = ParamSum("x")
    if retain == "scope":
        moved = measure.transform(first, revert=False).transform(second)
    elif retain == "steps":
        moved = measure.transform(first.revert(False)).transform(second.revert(False))
    else:
        moved = measure.transform(first.then(second).revert(False))
    recipe = CombinedCalculator(moved).filter(Sphere(2.5)) & measure
    if retain == "scope":
        assert recipe.to_signature().hash == "6146dbf134a0fa30aae4e74d717f9e30d06e33e054952e695553777ac1ae6065"
    subset, total = recipe(sim)
    assert (float(subset), float(total)) == (-3, 1)
    np.testing.assert_array_equal(sim["x"], [-2, -1, 4])
