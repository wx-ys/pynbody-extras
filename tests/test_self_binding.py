"""Isolated energies of the selected particles in their center-of-mass frame."""

from typing import get_type_hints

import numpy as np
import pynbody
import pytest
from native_helpers import require_native
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.calculate import CalculatorBase, Pipeline
from pynbodyext.calculate.store import InMemoryResultStore
from pynbodyext.filters import FamilyFilter
from pynbodyext.properties import ParamSum, SelfBinding
from pynbodyext.util import deps

G = units.G.in_units("kpc km^2 s^-2 Msol^-1")
ENERGY = units.Unit("Msol km^2 s^-2")


@pytest.fixture
def pair():
    sim = pynbody.new(dm=2)
    sim["pos"] = SimArray([[1.0, 2, 3], [4.0, 2, 3]], "kpc")
    sim["vel"] = SimArray([[10.0, 20, 10], [7.0, 16, 10]], "km s^-1")
    sim["mass"] = SimArray([2e10, 3e10], "Msol")
    return sim


@pytest.mark.parametrize("method", ["direct", "tree"])
@pytest.mark.parametrize(("softening", "distance"), [(0.0, 3), ("4000 pc", 5)])
def test_two_body_energy_counts_each_pair_once_and_is_boost_invariant(pair, method, softening, distance):
    require_native()
    pair["phi"] = SimArray([1e100, 1e100], "km^2 s^-2")
    calc = SelfBinding(method=method, softening=softening, threads=1)
    potential = -G * 2e10 * 3e10 / distance
    kinetic = 0.5 * (2e10 * 3e10 / 5e10) * 5**2
    for boost in (0.0, 1e14):
        pair["vel"][:] += boost
        before = pair["vel"].copy()
        energy = calc(pair)
        for key, expected in {
            "potential": potential,
            "kinetic": kinetic,
            "thermal": 0,
            "total": potential + kinetic,
        }.items():
            assert isinstance(energy[key], SimArray) and energy[key].shape == ()
            assert energy[key].units == ENERGY
            assert float(energy[key]) == pytest.approx(expected, rel=1e-12)
        assert energy["is_bound"] is True
        np.testing.assert_array_equal(pair["vel"], before)

    pair["vel"][0, 0] += 1e4
    assert calc(pair)["is_bound"] is False


@pytest.mark.parametrize("method", ["tree", "direct"])
def test_self_binding_retains_softened_interaction_between_compact_clusters(method):
    require_native()
    # The two clusters are just outside the Plummer near-field cut.
    sim = pynbody.new(dm=32)
    p = np.zeros((len(sim), 3))
    p[:, 0] = np.repeat([-1.405, 1.405], 16) + np.tile(np.linspace(-1e-6, 1e-6, 16), 2)
    mass = 1e7 * np.arange(1.0, len(sim) + 1)
    sim["pos"] = SimArray(p, "kpc")
    sim["vel"] = SimArray(np.zeros_like(p), "km s^-1")
    sim["mass"] = SimArray(mass, "Msol")
    i, j = np.triu_indices(len(sim), k=1)
    expected = -G * np.sum(mass[i] * mass[j] / np.sqrt((p[i, 0] - p[j, 0]) ** 2 + 1))
    # 0.55 accepts the opposite cell and respects the binding calculator's cap.
    result = SelfBinding(method=method, kernel="plummer", softening="1 kpc", theta=0.55)(sim)
    assert float(result["potential"]) == pytest.approx(expected, rel=2e-13)


def test_single_particle_has_no_self_interaction_or_bulk_kinetic_energy(pair):
    require_native()
    result = SelfBinding(softening="1 kpc", thermal_field="u")(pair[:1])
    assert result["is_bound"] is False
    for key in ("potential", "kinetic", "thermal", "total"):
        assert float(result[key]) == 0.0


def test_massless_tracer_does_not_make_a_singular_pair(pair):
    require_native()
    pair["pos"][1] = pair["pos"][0]
    pair["mass"][1] = 0
    pair["vel"][1] = 1e8
    result = SelfBinding()(pair)
    assert float(result["potential"]) == float(result["kinetic"]) == 0
    assert result["is_bound"] is False


def test_thermal_energy_only_uses_selected_gas_and_can_change_the_sign():
    require_native()
    sim = pynbody.new(gas=2, dm=1)
    sim["pos"] = SimArray([[0.0, 0, 0], [0.1, 0, 0], [3.0, 0, 0]], "kpc")
    sim["vel"] = SimArray(np.zeros((3, 3)), "km s^-1")
    sim["mass"] = SimArray([1e10, 1e20, 1e10], "Msol")
    sim.gas["u"] = SimArray([2e10, np.nan], "J kg^-1")
    selected = sim[[0, 2]]
    cold = SelfBinding()
    hot = SelfBinding(thermal_field="u")
    energy = Pipeline({"cold": cold, "hot": hot})(selected)
    assert energy["cold"]["is_bound"] is True
    assert energy["hot"]["is_bound"] is False
    assert float(energy["cold"]["thermal"]) == 0
    assert float(energy["hot"]["thermal"]) == pytest.approx(2e14)
    assert float(energy["hot"]["total"]) == pytest.approx(2e14 - G * 1e20 / 3)


@pytest.fixture
def single_gas():
    sim = pynbody.new(gas=1)
    sim["pos"].units = "kpc"
    sim["vel"].units = "km s^-1"
    sim["mass"] = SimArray([1.0], "Msol")
    return sim


def test_missing_thermal_field_is_never_derived(monkeypatch, single_gas):
    def reject_derivation(*args, **kwargs):
        pytest.fail("unexpected field derivation")

    monkeypatch.setattr(single_gas, "_derive_array", reject_derivation)
    with pytest.raises(KeyError, match="u"):
        SelfBinding(thermal_field="u")(single_gas)


@pytest.mark.parametrize("bad", [-1.0, np.inf, np.nan])
def test_invalid_gas_energy_is_rejected(bad, single_gas):
    single_gas.gas["u"] = SimArray([bad], "km^2 s^-2")
    with pytest.raises(ValueError, match="thermal"):
        SelfBinding(thermal_field="u")(single_gas)


def test_thermal_field_must_be_specific_energy(single_gas):
    single_gas.gas["heat"] = SimArray([2.0], "J")
    with pytest.raises(units.UnitsException):
        SelfBinding(thermal_field="heat")(single_gas)


def test_filtered_cosmological_recipe_and_units_survive_store_replay(pair):
    require_native()
    pair.properties.update(a=0.5, h=0.25)
    pair["mass"].units = "Msol h^-1"
    pair["pos"].units = "kpc a h^-1"
    pair["vel"].convert_units("m s^-1")
    pair["epsilon"] = SimArray([4000.0, 4000.0], "pc")
    calc = SelfBinding(softening=ParamSum("epsilon")).filter(FamilyFilter("dm"))
    assert get_type_hints(SelfBinding.calculate)["sim"] is pynbody.snapshot.SimSnap
    replay = CalculatorBase.from_key(calc.signature_key)
    assert replay.signature_key == calc.signature_key
    store = InMemoryResultStore()
    first = calc.run(pair, store=store)
    hit = replay.run(pair, store=store)
    assert hit.from_store and hit.store_ref == first.store_ref
    assert hit.value["is_bound"] is True
    assert float(hit.value["potential"].in_units(ENERGY)) == pytest.approx(-G * 8e10 * 12e10 / 10)
    assert float(hit.value["kinetic"].in_units(ENERGY)) == pytest.approx(0.5 * 4.8e10 * 5**2)


def test_tree_and_direct_agree_with_independent_pairs_on_a_gadget_view(subfind):
    require_native()
    gas = subfind.gas[np.arange(0, 512, 2)]
    context = gas.conversion_context()
    pos = np.asarray(gas["pos"], float) * gas["pos"].units.ratio("kpc", **context)
    mass = np.asarray(gas["mass"], float) * gas["mass"].units.ratio("Msol", **context)
    i, j = np.triu_indices(len(gas), k=1)
    expected = -G * np.sum(mass[i] * mass[j] / np.linalg.norm(pos[i] - pos[j], axis=1))
    for method, theta, tolerance in (("direct", 0, 1e-11), ("tree", 0, 1e-11), ("tree", 0.5, 1e-3)):
        result = SelfBinding(method=method, theta=theta, threads=1)(gas)
        assert float(result["potential"]) == pytest.approx(expected, rel=tolerance)


def test_coincident_particles_require_softening_and_fit_in_a_tree_leaf():
    require_native()
    sim = pynbody.new(dm=10)
    sim["pos"] = SimArray(np.zeros((10, 3)), "kpc")
    sim["vel"] = SimArray(np.zeros((10, 3)), "km s^-1")
    sim["mass"] = SimArray(np.ones(10), "Msol")
    with pytest.raises(ValueError, match="coincident"):
        SelfBinding()(sim)
    for kernel, factor in (("plummer", 1.0), ("spline", 2.8)):
        result = SelfBinding(softening="2 kpc", kernel=kernel)(sim)
        assert float(result["potential"]) == pytest.approx(-G * 45 * factor / 2)


def test_empty_and_weightless_views_have_no_center_of_mass(pair):
    with pytest.warns(UserWarning, match="no particles"), pytest.raises(ValueError, match="empty"):
        SelfBinding()(pair[:0])
    pair["mass"][:] = 0
    with pytest.raises(ValueError, match="total mass"):
        SelfBinding()(pair)


@pytest.mark.parametrize(("field", "value"), [("pos", np.nan), ("vel", np.inf), ("mass", np.nan), ("mass", -1)])
def test_invalid_particle_fields_are_rejected(pair, field, value):
    pair[field][0] = value
    with pytest.raises(ValueError, match="finite|nonnegative"):
        SelfBinding()(pair)


@pytest.mark.parametrize("field", ["pos", "vel", "mass"])
def test_fields_require_physical_units(pair, field):
    pair[field].units = "K"
    with pytest.raises(units.UnitsException):
        SelfBinding()(pair)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("method", "other"),
        ("kernel", "other"),
        ("theta", -1.0),
        ("theta", np.nan),
        ("theta", 1.0),
        ("theta", False),
        ("theta", "0.5"),
        ("threads", -1),
        ("threads", True),
        ("thermal_field", ""),
        ("softening", -1),
        ("softening", True),
        ("softening", [0.0, 1.0]),
        ("softening", np.inf),
        ("softening", np.nan),
    ],
)
def test_invalid_options_are_rejected(pair, name, value):
    with pytest.raises(ValueError, match=name):
        SelfBinding(**{name: value})(pair)


def test_missing_native_solver_names_the_extension(monkeypatch, pair):
    monkeypatch.setattr(deps, "GRAVITY_NATIVE_AVAILABLE", False)
    with pytest.raises(ImportError, match=r"pynbodyext\._native") as exc:
        SelfBinding()(pair)
    assert exc.value.name == deps.NATIVE_MODULE
