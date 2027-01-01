"""Physical units follow the particle transforms and the kind of reduction."""

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray
from pynbody.units import Unit

from pynbodyext.calculate import Bin1D, CalculatorBase, Pipeline
from pynbodyext.calculate.bins import statistics
from pynbodyext.calculate.bins.statistics import Sum
from pynbodyext.calculate.store.base import InMemoryResultStore, ResultRecord, ValueCodec


@pytest.fixture
def particles():
    sim = pynbody.new(dm=3)
    sim["pos"] = SimArray(np.zeros((3, 3)), "kpc")
    sim["smooth"] = SimArray([0.5, 0.5, 0.5], "kpc")
    sim["vz"] = SimArray([2.0, 999.0, -4.0], "km s^-1")
    sim["mass"] = SimArray([2.0, 1.0, 3.0], "Msol")
    return sim[[2, 0]]


def grid():
    return Bin1D("x", vmin=-1.25, vmax=1.25, nbins=5) @ Bin1D("y", vmin=-1.25, vmax=1.25, nbins=5)


@pytest.mark.parametrize("sph", [False, True])
@pytest.mark.parametrize(
    ("query", "expected", "units"),
    [
        ("vz.square.mean", 10.0, "km^2 s^-2"),
        ("vz.abs.sqrt.mean", (2 + np.sqrt(2)) / 2, "km^1/2 s^-1/2"),
        ("vz.abs.square.mean@mass", 11.2, "km^2 s^-2"),
        ("vz.square.sqrt.mean", 3.0, "km s^-1"),
        ("vz.square.median", 10.0, "km^2 s^-2"),
        ("vz.abs.log10.mean", np.log10(8) / 2, "1"),
        ("vz.square.log.mean", np.log(8), "1"),
    ],
)
def test_units_follow_each_particle_transform(particles, sph, query, expected, units):
    bins = grid()(particles)
    result = (bins.sph_render if sph else bins)[query]
    assert result.units == Unit(units)
    assert result.grid[2, 2] == pytest.approx(expected, rel=2e-6)
    assert particles["vz"].units == Unit("km s^-1")


def test_signed_weighted_sum_has_product_units_and_the_same_kernel_as_mass(particles):
    bins = grid()(particles)
    for view in (bins, bins.sph_render):
        momentum = view["vz.sum@mass"]
        assert momentum.units == Unit("Msol km s^-1")
        assert momentum.grid[2, 2] / view["mass.sum"].grid[2, 2] == pytest.approx(-8.0 / 5)
        assert view["vz.mean@mass"].units == Unit("km s^-1")
        assert view["vz.square.sum@mass"].units == Unit("Msol km^2 s^-2")
    assert bins["vz.sum@mass"].grid[2, 2] == -8
    assert bins.stat("vz", "sum", weight=np.array([3.0, 2.0])).units == Unit("km s^-1")
    assert Sum("sum")(np.array([-4.0, 2.0]), np.array([3.0, 2.0])) == -8


def test_empty_selection_preserves_pipeline_units(particles):
    bins = Bin1D("x", edges=[1, 2])(particles)
    for query in ("vz.square.mean", "vz.square.p16"):
        assert bins[query].units == Unit("km^2 s^-2")
        assert np.isnan(bins[query][0])


def test_portable_eager_queries_keep_transformed_units(particles):
    calc = Bin1D("x", edges=[-1, 1]).with_active(["vz.square.mean", "vz.abs.log10.mean", "vz.sum@mass"])
    replay = CalculatorBase.from_key(calc.signature_key)
    codec = ValueCodec(portable_only=True)
    stored = codec.decode(codec.encode(replay(particles)))
    np.testing.assert_allclose(stored["vz.square.mean"].in_units("m^2 s^-2"), [1e7])
    np.testing.assert_allclose(stored["vz.abs.log10.mean"].in_units("1"), [np.log10(8) / 2])
    np.testing.assert_allclose(stored["vz.sum@mass"].in_units("Msol km s^-1"), [-8])


def test_registered_ndarray_transform_retains_the_units_of_its_input(particles, monkeypatch):
    def double(values):
        assert type(values) is np.ndarray
        return values * 2

    monkeypatch.setitem(statistics._PIPELINE_TRANSFORMS, "double", double)
    bins = grid()(particles)
    for view in (bins, bins.sph_render):
        result = view["vz.square.double.mean"]
        assert result.units == Unit("km^2 s^-2")
        assert result.grid[2, 2] == pytest.approx(20)


def test_eager_measurement_keeps_pins_and_uses_current_recipe_names(particles):
    from pynbodyext.calculate.nodes.recipes import signature_from_key

    # Public recipe addresses captured at 05ee218.
    old_key = (
        'pe1:{"@core.calculate.Bin1D":{"active":{"items":["vz.square.mean"],"type":"tuple"},'
        '"edges":{"items":[-1,1],"type":"list"},"prop":"x"}}'
    )
    old = signature_from_key(old_key)
    axis = Bin1D("x", edges=[-1, 1])
    assert axis.to_signature().payload["class"] == "pynbodyext.calculate.Bin1D"
    assert CalculatorBase.from_key(axis.signature_key).to_signature().hash == axis.to_signature().hash
    with pytest.raises(ValueError, match="not explicitly registered"):
        CalculatorBase.from_key(old_key)
    eager = axis.with_active("vz.square.mean")
    store = InMemoryResultStore()
    previous = eager.run(particles)
    previous.value["vz.square.mean"].units = "km s^-1"
    with pytest.raises(ValueError, match="calculator"):
        store.store(previous, sim_signature=previous.provenance.sim_signature, calculator_signature=old)
    # Model a pre-existing historical record without publishing a new run under an old recipe.
    pin = store._put(
        ResultRecord(
            sim_signature=previous.provenance.sim_signature,
            calculator_signature_hash=old.hash,
            calculator_signature_text=old.to_json(),
            value=store.codec.encode_result(previous.value),
        )
    )
    fresh = eager.run(particles, store=store)
    assert not fresh.from_store
    assert fresh.store_ref.cache_key != pin.cache_key
    assert fresh.value["vz.square.mean"].units == Unit("km^2 s^-2")
    hit = CalculatorBase.from_key(eager.signature_key).run(particles, store=store)
    assert hit.from_store and hit.store_ref == fresh.store_ref
    assert store.fetch(pin).value["vz.square.mean"].units == Unit("km s^-1")
    for recipe, previous_hash in (
        (Pipeline({"profile": eager}), "6a2b28181249797e18f6a23ef16839d57dc62baa098b9a7bdf433fa182c2cc0a"),
        (eager @ Bin1D("y", edges=[-1, 1]), "b7e1629196cd2450c62665c748bf244febaf54648627880434965f99ad6ca178"),
    ):
        assert recipe.to_signature().hash != previous_hash
        assert CalculatorBase.from_key(recipe.signature_key).to_signature() == recipe.to_signature()
