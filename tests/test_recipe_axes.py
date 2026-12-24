"""Scientific boundaries are recipe inputs, independent of caller-owned arrays."""

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray

from pynbodyext.calculate import CalculatorBase
from pynbodyext.properties import (
    CGMProfile,
    ParamSum,
    PlanarTransport,
    RadialTransport,
    StarFormationHistory,
    WindProfile,
)


@pytest.fixture
def gas():
    sim = pynbody.new(gas=2)
    sim.properties.update(a=0.5, h=0.25)
    sim["pos"] = SimArray([[0.0, 0, 0.75], [0.0, 0, 1.25]], "kpc a h^-1")
    sim["vel"] = SimArray([[0.0, 0, 1.0], [0.0, 0, -1.0]], "km s^-1")
    sim["mass"] = SimArray([1.0, 2.0], "Msol")
    sim["temp"] = SimArray([1e4, 1e5], "K")
    sim["rho"] = SimArray([1.0, 2.0], "Msol kpc^-3")
    sim["ne"] = SimArray([1.0, 2.0], "cm^-3")
    sim["nH"] = SimArray([1.0, 2.0], "cm^-3")
    return sim


@pytest.mark.parametrize(
    ("factory", "name"),
    [(PlanarTransport, "height_edges"), (RadialTransport, "radial_edges"), (CGMProfile, "radial_edges")],
)
@pytest.mark.parametrize("labelled", [False, True])
def test_long_shells_and_temperature_cuts_roundtrip(gas, factory, name, labelled):
    edges = np.arange(17, dtype=float)
    values = SimArray(edges * 2000, "pc") if labelled else edges.copy()
    cuts = np.arange(1, 19, dtype=float) * 1e4
    recipe = factory(values, temperature_cuts=cuts)
    expected = factory(edges.tolist(), temperature_cuts=cuts.tolist())(gas)
    values[1] = 0
    cuts[1] = 0
    replay = CalculatorBase.from_key(recipe.signature_key)
    assert replay.signature_key == recipe.signature_key
    for result in (recipe(gas), replay(gas)):
        np.testing.assert_allclose(result[name].in_units("kpc"), edges * 2)
        for quantity in ("temperature_cuts", "mass" if factory is CGMProfile else "mass_flux"):
            np.testing.assert_allclose(result[quantity], expected[quantity])


def test_history_replays_time_windows_and_radial_limits_in_physical_units():
    stars = pynbody.new(star=2)
    stars["pos"] = SimArray([[1.0, 0, 0], [16.0, 0, 0]], "kpc")
    stars["tform"] = SimArray([0.5, 1.0], "Gyr")
    stars["mass"] = SimArray([1.0, 2.0], "Msol")
    job = StarFormationHistory(
        SimArray(np.linspace(0.0, 1000, 17), "Myr"),
        radial_edges=SimArray(np.arange(17) * 1000.0, "pc"),
        windows=SimArray(np.arange(1, 18) * 50.0, "Myr"),
        mass_field="mass",
        now=1.0,
    )
    replay = CalculatorBase.from_key(job.signature_key)
    for result in (job(stars), replay(stars)):
        assert result["count"][1, 8] == result["count"][-1, -1] == 1
        np.testing.assert_allclose(result["windows"].in_units("Myr"), np.arange(1, 18) * 50)
        np.testing.assert_allclose(result["radial_edges"].in_units("kpc"), np.arange(17))


@pytest.mark.parametrize("factory", [RadialTransport, WindProfile])
def test_dynamic_edges_remain_live_but_mutable_values_are_detached(gas, factory):
    gas["dr"] = SimArray([1.0, 1.0], "kpc")
    last = SimArray(4000.0, "pc")
    bounds = [0.0, ParamSum("dr"), last]
    job = factory(bounds)
    key = job.signature_key
    bounds[0] = 1.0
    last[...] = 100.0
    assert job.signature_key == key
    np.testing.assert_allclose(job(gas)["radial_edges"].in_units("kpc"), [0, 2, 4])
    gas["dr"][:] = 1.5
    np.testing.assert_allclose(job(gas)["radial_edges"].in_units("kpc"), [0, 3, 4])


@pytest.mark.parametrize("kind", ["list", "array", "quantity"])
def test_existing_short_recipes_keep_constructor_spelling_and_detach_values(gas, kind):
    values = [0.0, 1.0, 2.0]
    if kind == "array":
        values = np.asarray(values)
    elif kind == "quantity":
        values = SimArray(values, "kpc")
    job = RadialTransport(values)
    key = job.signature_key
    if kind == "list":
        assert '"type":"list"' in key
    else:
        assert '"storage":"inline"' in key
    values[1] = 1.75
    assert job.signature_key == key
    rebuilt = CalculatorBase.from_key(key)
    assert rebuilt.signature_key == key
    np.testing.assert_array_equal(job(gas)["mass_flux"], rebuilt(gas)["mass_flux"])


@pytest.mark.parametrize("n", [3, 17])
def test_wrapped_transport_boundaries_match_plain_units_and_replay(gas, n):
    edges = SimArray(np.arange(n) * 2000.0, "pc")
    wrapped = np.ma.array(edges, mask=False)
    job = RadialTransport(wrapped)
    assert job.signature_key == RadialTransport(edges).signature_key
    for calc in (job, CalculatorBase.from_key(job.signature_key), RadialTransport(lambda sim: wrapped)):
        np.testing.assert_allclose(calc(gas)["radial_edges"].in_units("kpc"), 2 * np.arange(n))
    wrapped.mask[1] = True
    with pytest.raises(ValueError, match="masked"):
        RadialTransport(wrapped)
    with pytest.raises(ValueError, match="masked"):
        RadialTransport(lambda sim: wrapped)(gas)


def test_dynamic_shell_edge_is_checked_before_scalar_extraction(gas):
    edge = np.ma.array(SimArray(2000.0, "pc"), mask=False)
    job = RadialTransport([0.0, lambda sim: edge, 2.0])
    np.testing.assert_allclose(job(gas)["radial_edges"].in_units("kpc"), [0, 2, 4])
    edge.mask = True
    with pytest.raises(ValueError, match="masked"):
        job(gas)
