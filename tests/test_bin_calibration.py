"""Physical control for grid membership, line emission and replay at different epochs."""

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray

from pynbodyext import properties as p
from pynbodyext.calculate import Bin1D, CalculatorBase, ConstantProperty, InMemoryResultStore, Pipeline


@pytest.fixture
def frames():
    sim = pynbody.new(gas=3)
    sim.properties.update(a=1.0, h=1.0)
    sim["pos"] = SimArray([[0.25, 0.25, 0], [0.75, 0.25, 0], [1.5, 0.25, 0]], "kpc")
    sim["mass"] = SimArray([1.0, 3.0, 5.0], "Msol")
    sim["vel"].units = "km s^-1"
    sim["vz"][:] = [-5, 5, 5]
    ref = pynbody.new(dm=1)
    ref.properties.update(a=0.5, h=0.5)
    return sim, ref


def replays(plan):
    return plan, CalculatorBase.from_key(plan.signature_key)


@pytest.mark.parametrize("target", ["kpc", "kpc a", "kpc h^-1"])
@pytest.mark.parametrize("provider", ["literal", "masked", "calculator", "callable"])
def test_generated_limits_use_their_own_calibration(frames, target, provider):
    sim, ref = frames
    sim["pos"].units = target

    # At a = 0.5, 1 kpc a is 0.5 kpc. At h = 0.5, 0.5 kpc/h is 1 kpc.
    def limit(number, unit):
        value = SimArray(number, unit, sim=ref)
        if provider == "masked":
            return np.ma.array(value, mask=False)
        if provider == "calculator":
            return ConstantProperty(value)
        if provider == "callable":
            return lambda sim: value
        return value

    plan = Bin1D("x", limit(1.0, "kpc a"), limit(0.5, "kpc h^-1"), 1)
    for calc in (plan,) if provider == "callable" else replays(plan):
        bins = calc(sim)
        np.testing.assert_array_equal(bins.edges, [0.5, 1.0])
        np.testing.assert_array_equal(bins["mass.sum"], [3.0])


@pytest.mark.parametrize(("key", "unit"), [("a", "kpc a"), ("h", "kpc h^-1")])
@pytest.mark.parametrize("limit_unit", ["physical", "native"])
def test_limit_cannot_supply_a_missing_axis_factor(frames, key, unit, limit_unit):
    sim, ref = frames
    sim["pos"].units = unit
    sim.properties.pop(key)
    other = "h" if key == "a" else "a"
    ref.properties[other] = sim.properties[other]
    limit = SimArray(1.0, "kpc" if limit_unit == "physical" else unit, sim=ref)
    store = InMemoryResultStore()
    for calc in replays(Bin1D("x", 0, limit, 1)):
        with pytest.raises((ValueError, pynbody.units.UnitsException)):
            calc.run(sim, store=store)
    assert not store.list_refs()

    # Raw limits require no conversion. A physical target also needs no
    # target epoch, even if the supplied limit uses one.
    np.testing.assert_array_equal(Bin1D("x", 0, 1, 1)(sim)["mass.sum"], [4])
    sim["pos"].units = "kpc"
    calibrated = SimArray(1.0, unit, sim=ref)
    for calc in replays(Bin1D("x", 0, calibrated, 1)):
        np.testing.assert_array_equal(calc(sim)["mass.sum"], [1 if key == "a" else 9])


def test_spectrum_selects_the_physical_rows_in_both_orders(frames):
    sim, ref = frames

    def observe(source):
        sky = Bin1D("x", 0, SimArray(1.0, "kpc a", sim=source), 1) @ Bin1D("y", edges=[0, 1])
        velocity = np.ma.array(SimArray(5000.0, "m s^-1"), mask=False)
        return p.PPVCube(sky, [-10, 0, 10], systemic_velocity=velocity)

    small, large = observe(ref), observe(sim)
    assert small.signature_key != large.signature_key
    for pair in ((small, large), (large, small)):
        plan = Pipeline({"first": pair[0], "second": pair[1]})
        for calc in replays(plan):
            data = calc(sim)
            for key, task in zip(("first", "second"), pair, strict=True):
                expected = [1, 0] if task is small else [1, 3]
                np.testing.assert_array_equal(p.ppv_spectrum(data[key]), expected)
                assert float(data[key]["systemic_velocity"]) == 5.0


@pytest.mark.parametrize("form", ["edges", "pairs", "scalars", "dynamic", "custom"])
def test_explicit_partitions_cannot_relabel_foreign_coordinates(frames, form):
    sim, ref = frames
    sim["pos"].units = "kpc a"
    bounds = SimArray([0.0, 1.0], "kpc a", sim=ref)
    if form == "pairs":
        plan = Bin1D("x", lows=[0], highs=bounds[1:])
    elif form == "scalars":
        plan = Bin1D("x", edges=[0, SimArray(1.0, "kpc a", sim=ref)])
    elif form == "dynamic":
        plan = Bin1D("x", edges=ConstantProperty(bounds))
    elif form == "custom":
        plan = Bin1D("x", 0, 2, 1, mode=lambda *args: bounds)
    else:
        plan = Bin1D("x", edges=np.ma.array(bounds, mask=False))
    store = InMemoryResultStore()
    with pytest.raises(ValueError, match="calibration"):
        plan.run(sim, store=store)
    assert not store.list_refs()


@pytest.mark.parametrize("source", ["plain", "masked", "detached"])
def test_coordinate_conversion_precedes_assignment_and_quantiles(frames, source):
    sim, ref = frames
    column = SimArray([0.5, 1.5, 3.0], "kpc a", sim=ref)
    if source == "masked":
        column[2] = np.finfo(float).max
        column = np.ma.array(column, mask=[False, False, True])
    if source == "detached":
        column = CalculatorBase.from_key(ConstantProperty(column).signature_key)(sim)
    plan = Bin1D(ConstantProperty(column), 0, "1 kpc", 2, mode="equaln")
    for calc in replays(plan):
        grid = calc(sim)
        np.testing.assert_array_equal(grid.edges, [0, 0.5, 1])
        np.testing.assert_array_equal(grid["mass.sum"], [1, 3])
    np.testing.assert_array_equal(np.asarray(column)[:2], [0.5, 1.5])


def test_relevant_factors_only_and_unbound_limits_use_the_axis_frame(frames):
    sim, ref = frames
    sim["pos"].units = "kpc a"
    sim.properties["a"] = 0.5
    for plan in (
        Bin1D("x", edges=SimArray([0, 1], "kpc a", sim=ref)),
        Bin1D("x", 0, SimArray(1.0, "kpc a"), 1),
        Bin1D("x", 0, "0.5 kpc", 1),
    ):
        for calc in replays(plan):
            np.testing.assert_array_equal(calc(sim)["mass.sum"], [4])


def test_masked_velocity_and_channel_masses_survive_managed_copy(frames):
    sim, ref = frames
    sim["vz"][:] = [-5, 4, 5]
    velocity = np.ma.array(SimArray(2500.0, "m s^-1 h^-1", sim=ref), mask=False)
    sky = Bin1D("x", 0, 2, 1) @ Bin1D("y", 0, 1, 1)
    cube = p.PPVCube(sky, [-10, 0, 10], systemic_velocity=ConstantProperty(velocity))
    graph = Pipeline({"map": cube})
    for data in (cube(sim), graph(sim)["map"], CalculatorBase.from_key(graph.signature_key)(sim)["map"]):
        assert float(data["systemic_velocity"]) == 5
        np.testing.assert_array_equal(p.ppv_spectrum(data), [4, 5])


def test_frozen_calibration_and_mask_do_not_follow_later_edits(frames):
    sim, ref = frames
    value = np.ma.array(SimArray([1.0, 2.0], "kpc a", sim=ref), mask=[False, True], fill_value=-1, hard_mask=True)
    result = Pipeline({"x": ConstantProperty(value)})(sim)["x"]
    assert not np.shares_memory(result, value) and not np.shares_memory(result.mask, value.mask)
    ref.properties["a"] = 1.0
    value.data[0] = 7
    value.mask[:] = False
    assert result.hardmask and result.fill_value == -1
    np.testing.assert_array_equal(result.mask, [False, True])
    np.testing.assert_array_equal(result.data.in_units("kpc"), [0.5, 1])


@pytest.mark.parametrize("dtype", [np.uint8, np.float32])
def test_copy_keeps_default_fill_outside_the_storage_dtype(frames, dtype):
    sim, ref = frames
    data = SimArray(np.array([1, 2], dtype=dtype), "kpc a", sim=ref)
    value = np.ma.array(data, mask=[False, True])
    graph = Pipeline({"x": ConstantProperty(value)})
    store = InMemoryResultStore()
    for plan in replays(graph):
        result = plan.run(sim, store=store, reuse=False)
        for measured in (result.value["x"], store.fetch(result.store_ref).value["x"]):
            assert measured.dtype == dtype
            assert measured.fill_value == value.fill_value
            np.testing.assert_array_equal(measured.mask, value.mask)
            np.testing.assert_array_equal(measured.data.in_units("kpc"), [0.5, 1.0])


def test_version_separates_derived_measurements_from_prior_pins(frames, monkeypatch):
    sim, _ = frames
    store = InMemoryResultStore()

    def make():
        return Bin1D("x", edges=[0, 1])["mass.sum"]

    with monkeypatch.context() as previous:
        previous.setattr(Bin1D, "signature_version", 1)
        old = make().run(sim, store=store)
    current = make().run(sim, store=store)
    assert not current.from_store and current.store_ref.cache_key != old.store_ref.cache_key
    assert make().run(sim, store=store).from_store
    np.testing.assert_array_equal(store.fetch(old.store_ref).value, [4])
