"""Native gas-only fields, dependencies, access order and calculator integration."""

from itertools import permutations
from pathlib import Path

import numpy as np
import pynbody
import pytest
from pynbody import units
from pynbody.array import SimArray
from pynbody.snapshot import FamilySubSnap, SimSnap
from pynbody.snapshot.copy_on_access import CopyOnAccessSimSnap

from pynbodyext.calculate import CalculatorBase, Pipeline
from pynbodyext.calculate.runtime.sim_identity import snapshot_identity
from pynbodyext.database.particle_cache import isolated_root
from pynbodyext.filters import FamilyFilter, HighPass
from pynbodyext.properties import GasSpecies, HydrogenPartition, IonizationEquilibrium, ParamSum, ParticleSample
from pynbodyext.snapshots import GasFieldSnap, with_gas_fields
from pynbodyext.util.arrays import get_array, has_array

FIELDS = {"mH", "nH", "nHI", "nH2", "nHII", "mNeutral", "mHI", "mHII", "mH2", "temp_ideal"}
MP = units.m_p.in_units("g")


def cells(*, mixed=True, cls=GasFieldSnap, h=0.5):
    s = pynbody.new(gas=3, star=int(mixed), dm=int(mixed), class_=cls)
    s.properties.update(a=0.25, h=h)
    s["mass"] = SimArray([2, 4, 8, 3, 5][: len(s)], "Msol h^-1")
    s["pos"].units, s["vel"].units = "kpc", "km s^-1"
    s["iord"] = np.arange(10, 10 + len(s), dtype=np.uint64)
    g = s.gas
    g["rho"] = SimArray(MP * np.array([1, 2, 4]), "g cm^-3 h^2 a^-3")
    g["u"] = SimArray(np.array([2, 3, 4], dtype="f4"), "km^2 s^-2")
    g["GFM_Metals"] = SimArray([[0.5, 0.5], [0.625, 0.375], [0.75, 0.25]], "1")
    g["NeutralHydrogenAbundance"] = SimArray([1.0, 0.25, 0.0], "1")
    g["ElectronAbundance"] = SimArray([0.0, 0.8, 1.1], "1")
    return s


def test_scope_zero_copy_and_native_registration():
    plain = cells(cls=SimSnap)
    assert not (FIELDS & set(plain.derivable_keys()))
    assert not has_array(plain.gas, "mNeutral")
    native = plain.find_deriving_function("temp")
    s = cells()
    assert isinstance(s.gas, FamilySubSnap)
    assert FIELDS <= set(s.gas.derivable_keys())
    assert native is s.find_deriving_function("temp")
    assert "mH" not in s.gas.keys()
    assert isinstance(get_array(s.gas, "mH"), SimArray)
    assert np.shares_memory(s.gas["mH"], s.gas["mH"])
    assert s.gas.is_derived_array("mH")
    assert not s.gas["mH"].flags.writeable
    with pytest.raises(RuntimeError, match="writable"):
        s.gas["mH"] = np.zeros(3)
    assert "mH" not in s.keys()
    assert not has_array(plain.gas, "mH")


@pytest.mark.parametrize("order", list(permutations(("all", "gas", "star", "dm"))))
def test_mixed_access_orders_do_not_promote_or_evict_gas(order):
    s = cells()
    cached = None
    for name in order:
        view = s if name == "all" else getattr(s, name)
        if name == "gas":
            cached = view["mNeutral"]
        else:
            with pytest.raises(KeyError):
                view["mNeutral"]
        if cached is not None:
            assert np.shares_memory(cached, s.gas["mNeutral"])
        assert "mNeutral" not in s.keys()
    np.testing.assert_allclose(s.gas["mNeutral"], [2, 1.25, 0])
    np.testing.assert_allclose(s.gas[[2, 0, 0]]["mNeutral"], [0, 2, 2])
    np.testing.assert_allclose(s[[2, 0, 0, 3]].gas["mNeutral"], [0, 2, 2])
    assert len(s.gas[:0]["mNeutral"]) == 0
    with pytest.raises(KeyError):
        s[[0, 3]]["mNeutral"]
    assert np.shares_memory(cached, s.gas["mNeutral"])


@pytest.mark.parametrize("mixed", (False, True))
@pytest.mark.parametrize("source", ("mass", "NeutralHydrogenAbundance", "GFM_Metals"))
@pytest.mark.parametrize("fork", ("original", "lazy", "database"))
def test_native_dependency_invalidation_and_fork_isolation(mixed, source, fork):
    parent = cells(mixed=mixed)
    np.testing.assert_allclose(parent.gas["mNeutral"], [2, 1.25, 0])
    s = {"original": lambda x: x, "lazy": with_gas_fields, "database": isolated_root}[fork](parent)
    g = s.gas
    assert g["mNeutral"][0] == 2
    assert g.is_derived_array("mNeutral")
    if not mixed:
        assert s["mNeutral"][0] == 2
    temp = g["temp_ideal"]
    if source == "GFM_Metals":
        g[source][0, 0] /= 2
    else:
        g[source][0] /= 2
    assert "mNeutral" not in g.keys()
    np.testing.assert_allclose(g["mNeutral"], [1, 1.25, 0])
    assert np.shares_memory(temp, g["temp_ideal"]) == (source != "GFM_Metals")
    if fork != "original":
        np.testing.assert_allclose(parent.gas["mNeutral"], [2, 1.25, 0])


@pytest.mark.parametrize("select", [lambda s: s.gas[:2], lambda s: s[:2].gas, lambda s: s.gas[[0, 1]]])
@pytest.mark.parametrize("wrap", [lambda s: s, with_gas_fields, isolated_root])
def test_editing_sliced_family_inputs_invalidates_the_root(select, wrap):
    parent = cells()
    s = wrap(parent)
    view = select(s)
    np.testing.assert_allclose(view["mNeutral"], [2, 1.25])
    view["NeutralHydrogenAbundance"][0] *= 0.5
    np.testing.assert_allclose(s.gas["mNeutral"], [1, 1.25, 0])
    view["GFM_Metals"][1, 0] *= 0.5
    np.testing.assert_allclose(view["mNeutral"], [1, 0.625])
    view["mass"][0] *= 0.5
    np.testing.assert_allclose(s.gas["mNeutral"], [0.5, 0.625, 0])
    if s is not parent:
        np.testing.assert_allclose(parent.gas["mNeutral"], [2, 1.25, 0])


@pytest.mark.parametrize("wrap", [lambda s: s, with_gas_fields, isolated_root])
def test_repeated_physical_units_reuse_the_native_basis_across_epochs(monkeypatch, wrap):
    cache = {}
    monkeypatch.setattr(type(wrap(cells())), "_units_conversion_cache", cache)
    for i, h in enumerate((0.5, 1.0, 0.75)):
        sim = wrap(cells(h=h))
        sim.properties["a"] = a = 0.25 * (i + 1)
        sim.gas["rho"]
        sim.physical_units()
        np.testing.assert_allclose(sim.gas["nH"].in_units("cm^-3"), np.array([0.5, 1.25, 3]) * h**2 / a**3)
        np.testing.assert_allclose(sim.gas["mNeutral"].in_units("Msol"), np.array([1, 0.625, 0]) / h)
        if i == 0:
            entries = len(cache)
            assert entries > 0
        else:
            assert len(cache) == entries


@pytest.mark.parametrize("distance, velocity", [("1000 pc", "1000 m s^-1"), ("1.00001 kpc", "m s^-1")])
def test_explicit_physical_basis_preserves_native_labels_and_scaling(distance, velocity):
    plain, scoped = cells(cls=SimSnap), cells()
    for s in (plain, scoped):
        s["pos"].units, s["vel"].units = "kpc a h^-1", "km s^-1 a^1/2"
        s["pos"][:] = 2.0
        s["vel"][:] = 3.0
        s.physical_units(distance=distance, velocity=velocity)
    for field in ("pos", "vel", "mass"):
        assert str(scoped[field].units) == str(plain[field].units)
        np.testing.assert_array_equal(np.asarray(scoped[field]), np.asarray(plain[field]))


def test_lazy_opt_in_on_existing_snapshots_and_views():
    raw = cells(cls=SimSnap)
    s = with_gas_fields(raw)
    assert isinstance(s, CopyOnAccessSimSnap) and not s.keys()
    assert snapshot_identity(s)[0] == "session"
    np.testing.assert_allclose(s.gas["mNeutral"], [2, 1.25, 0])
    assert "rho" not in s.gas.keys() and "u" not in s.gas.keys()
    assert not has_array(raw.gas, "mNeutral")
    s.gas["mass"][0] *= 2
    assert s.gas["mNeutral"][0] == 4 and raw.gas["mass"][0] == 2
    selected = with_gas_fields(raw.gas[[1, 0, 1]])
    np.testing.assert_allclose(selected["mNeutral"], [1.25, 2, 1.25])
    assert snapshot_identity(selected)[0] == "session"


def test_species_and_energy_agree_with_analytic_and_calculator_values():
    s = cells()
    g = s.gas
    x = np.array([0.5, 0.625, 0.75])
    nh = x * [16, 32, 64]
    np.testing.assert_allclose(g["nH"].in_units("cm^-3"), nh)
    np.testing.assert_allclose(g["mH"].in_units("Msol"), [2, 5, 12])
    np.testing.assert_allclose(g["mNeutral"] + g["mHII"], g["mH"])
    np.testing.assert_allclose(g["mHII"], [0, 3.75, 12])
    with pytest.raises(KeyError, match="HIMassFraction"):
        g["mHI"]
    with pytest.raises(KeyError, match="H2IMassFraction"):
        g["mH2"]
    expected = (
        (8 / 3)
        * MP
        * np.array([2, 3, 4])
        * 1e10
        / (units.k.in_units("erg K^-1") * (1 + 3 * x + 4 * x * np.array([0, 0.8, 1.1])))
    )
    np.testing.assert_allclose(g["temp_ideal"].in_units("K"), expected)
    assert "temp" not in g.keys()
    split = HydrogenPartition("NeutralHydrogenAbundance", hydrogen_fraction=("GFM_Metals", 0))(s)
    for field in ("nH", "mH", "mNeutral", "mHII"):
        np.testing.assert_array_equal(g[field], split[field])
        assert g[field].units == split[field].units
    ions = IonizationEquilibrium(
        ("GFM_Metals", 0), temperature_field=None, thermal_field="u", electron_abundance="ElectronAbundance"
    )
    np.testing.assert_array_equal(g["temp_ideal"], ions(s)["temperature"])
    old = g["temp_ideal"].copy()
    g["ElectronAbundance"][1] += 0.5
    assert g["temp_ideal"][1] < old[1]
    g["u"] *= 2
    assert g["temp_ideal"][0] == 2 * old[0]


def test_explicit_species_are_gas_mass_fractions_and_include_both_h2_nuclei():
    s = cells()
    g = s.gas
    g["HIMassFraction"] = [0.25, 0.25, 0.0]
    g["NeutralHydrogenAbundance"][1] = 0.6
    g["HIIMassFraction"] = [0, 0.25, 0.75]
    g["H2IMassFraction"] = [0.25, 0.125, 0.0]
    np.testing.assert_allclose(g["mHI"], [1, 2, 0])
    np.testing.assert_allclose(g["mHII"], [0, 2, 12])
    np.testing.assert_allclose(g["mH2"], [1, 1, 0])
    np.testing.assert_allclose(g["mHI"] + g["mHII"] + g["mH2"], g["mH"])
    model = GasSpecies(
        ("GFM_Metals", 0),
        fraction_basis="gas",
        hi_fraction="HIMassFraction",
        hii_fraction="HIIMassFraction",
        h2_fraction="H2IMassFraction",
    )
    data = model(s)
    for species, count in [("HI", 1), ("HII", 1), ("H2", 2)]:
        np.testing.assert_array_equal(g["n" + species], data["n" + species])
        mass = np.asarray(g["m" + species].in_units("g"))
        volume = np.asarray(g["mass"].in_units("g")) / np.asarray(g["rho"].in_units("g cm^-3"))
        np.testing.assert_allclose(mass, np.asarray(data["n" + species]) * count * MP * volume)


@pytest.mark.parametrize(
    "field,value",
    [("HIMassFraction", 1.01), ("HIMassFraction", -0.01), ("HIMassFraction", np.nan), ("HIMassFraction", np.inf)],
)
def test_invalid_fields_fail_without_installing_a_partial_result(field, value):
    g = cells().gas
    g[field] = SimArray([0, value, 1], "1")
    with pytest.raises(ValueError):
        g["mHI"]
    assert "mHI" not in g.keys()
    g[field][1] = 0.5
    np.testing.assert_allclose(g["mHI"], [0, 4, 16])


def test_stored_fields_win_and_another_family_cannot_trigger_mixed_promotion():
    s = cells()
    s.gas["mH"] = SimArray([1000, 4000, 7000], "0.001 Msol")
    assert not s.gas.is_derived_array("mH")
    np.testing.assert_allclose(s.gas["mNeutral"], [1, 1, 0])
    s.star["mHI"] = SimArray([50], "Msol")
    s.gas["HIMassFraction"] = [0.25, 0.25, 0.0]
    with pytest.raises(ValueError, match="mHI.*star"):
        s.gas["mHI"]
    np.testing.assert_array_equal(s.star["mHI"], [50])
    assert not has_array(s, "mHI")


def test_filtered_calculators_replay_and_multiple_snapshots():
    selection = FamilyFilter("gas") & HighPass("iord", 10)
    pipeline = Pipeline(
        {
            "mass": ParamSum("mNeutral").filter(selection),
            "sample": ParticleSample([11, 10, 11], fields={"mH": "Msol"}).filter(FamilyFilter("gas")),
        }
    )
    replay = CalculatorBase.from_key(pipeline.signature_key)
    for h in [0.5, 1, 0.5]:
        s = cells(h=h)
        value = replay(s)
        assert value["mass"].in_units("Msol") == pytest.approx(0.625 / h)
        np.testing.assert_allclose(value["sample"]["fields"]["mH"], np.array([2.5, 1, 2.5]) / h)
        # Preserve repeated parent membership and both predicate orders.
        for joint in [selection, HighPass("iord", 10) & FamilyFilter("gas")]:
            result = ParamSum("mNeutral").filter(joint).run(s[[2, 1, 1, 0, 3]])
            assert result.value.in_units("Msol") == pytest.approx(1.25 / h)
            assert result.selection_observations.origins[0].indices == (2, 1, 1)


@pytest.mark.parametrize("mixed", [False, True])
def test_presence_change_column_replacement_and_removal(mixed):
    s = cells(mixed=mixed)
    g = s.gas
    owner = g if mixed else s
    for name in ("mHII", "nHII"):
        np.testing.assert_allclose(g[name], g[name[:1] + "H"] * (1 - g["NeutralHydrogenAbundance"]))
    owner["HIIMassFraction"] = [0.1, 0.25, 0.5]
    for name in ("mHII", "nHII"):
        assert name not in g.keys()
    np.testing.assert_allclose(g["mHII"], [0.4, 2.0, 8.0])
    np.testing.assert_allclose(g["nHII"], [1.6, 8.0, 32.0])
    owner["HIIMassFraction"] = np.zeros(3)
    np.testing.assert_array_equal(g["mHII"], 0)
    np.testing.assert_array_equal(g["nHII"], 0)
    del owner["HIIMassFraction"]
    np.testing.assert_allclose(g["mHII"], [0, 3.75, 12])
    assert "mH" in g.keys()
    del owner["GFM_Metals"]
    assert "mHII" not in g.keys() and "mH" not in g.keys()
    with pytest.raises(KeyError):
        g["mHII"]


def test_cached_model_cannot_become_stored_energy():
    class Model(GasFieldSnap):
        pass

    @Model.derived_array
    def u(sim):
        return SimArray(np.ones(len(sim)), "km^2 s^-2")

    root = cells(cls=Model)
    del root.gas["u"]
    for warm in [False, True]:
        if warm:
            assert root.gas["u"][0] == 1
        for s in [root, with_gas_fields(root)]:
            with pytest.raises(KeyError):
                s.gas["temp_ideal"]
            assert "temp_ideal" not in s.gas.keys()


def test_native_and_inherited_registrations_take_precedence(monkeypatch):
    class Parent(SimSnap):
        pass

    class FileReader(Parent):
        pass

    @Parent.derived_array
    def mHI(sim):
        return sim["mass"] * 0.125

    plain = cells(cls=FileReader)
    fork = with_gas_fields(plain)
    assert fork.find_deriving_function("mHI") is mHI
    np.testing.assert_array_equal(fork.gas["mHI"], plain.gas["mHI"])
    monkeypatch.setitem(SimSnap._derived_array_registry[SimSnap], "mHI", mHI)
    s = cells()
    assert s.find_deriving_function("mHI") is mHI
    np.testing.assert_allclose(s.gas["mHI"], s.gas["mass"] * 0.125)


@pytest.mark.parametrize("preload", [False, True])
def test_each_partial_family_and_intersection_observes_local_fields(preload):
    s = cells()
    if preload:
        s.gas["mNeutral"]
    parent = s[[0, 1, 2, 3, 4]]
    both = parent.gas.intersect(s[[0, 2, 4]])
    np.testing.assert_array_equal(both.gas["iord"], [10, 12])
    np.testing.assert_allclose(both.gas["mNeutral"], [2, 0])
    for key in ("mNeutral", "mHI", "nHI", "temp_ideal"):
        for f in (s.star, s.dm):
            with pytest.raises(KeyError):
                f[key]
    s.gas["GFM_Metals"][0, 0] = 0.25
    np.testing.assert_allclose(both.gas["mNeutral"], [1, 0])
    np.testing.assert_allclose(s.gas["mNeutral"], [1, 1.25, 0])


@pytest.mark.parametrize("select", [lambda s: s, lambda s: s.gas, lambda s: s.gas[[1, 0, 1]]])
@pytest.mark.parametrize("mixed", [False, True])
def test_forked_family_uses_explicit_ionized_input(select, mixed):
    base = cells(cls=SimSnap, mixed=mixed)
    base.gas["HIIMassFraction"] = [0.1, 0.25, 0.5]
    source = select(base)
    fork = with_gas_fields(source)
    expected = source.gas["mass"].in_units("Msol") * source.gas["HIIMassFraction"]
    np.testing.assert_allclose(fork.gas["mHII"], expected)


def test_native_density_estimate_cannot_promote_over_stored_gas():
    s = pynbody.new(gas=3, dm=80, class_=GasFieldSnap)
    s.gas["rho"] = SimArray([2.0, 4.0, 6.0], "Msol kpc^-3")
    for view in [s.dm, s]:
        with pytest.raises(KeyError):
            view["rho"]
    np.testing.assert_array_equal(s.gas["rho"], [2.0, 4.0, 6.0])
    assert "rho" not in s.keys()


@pytest.mark.parametrize("preload", [False, True])
def test_derived_threshold_needs_family_scope_and_observes_membership(preload):
    s = cells()
    if preload:
        s.gas["mNeutral"]
    gas = FamilyFilter("gas")
    rich = HighPass("mNeutral", "1.5 Msol")
    for both in (rich & gas, gas & rich):
        # Both predicates use the same parent. A mixed parent cannot supply
        # gas-only values to the threshold, irrespective of evaluation order.
        with pytest.raises(KeyError):
            both(s)
        np.testing.assert_array_equal(both(s.gas), [True, False, False])
    run = Pipeline({"good": ParamSum("mH").filter(rich)}).filter(gas).run(s)
    assert run.value["good"].in_units("Msol") == pytest.approx(2.0)
    assert "mNeutral" not in s.keys()


@pytest.mark.parametrize("dm", [0, 2])
def test_adding_stored_sibling_after_derivation_cannot_sever_dependencies(dm):
    s = pynbody.new(gas=2, star=1, dm=dm, class_=GasFieldSnap)
    s["mass"] = SimArray(np.full(len(s), 4.0), "Msol")
    s.gas["HIMassFraction"] = [0.25, 0.5]
    assert s.gas["mHI"][0] == 1
    with pytest.raises(ValueError, match="mHI.*star"):
        s.star["mHI"] = SimArray([9.0], "Msol")
    assert s.gas.is_derived_array("mHI") and "mHI" not in s.keys()
    s.gas["mass"][0] = 40
    assert s.gas["mHI"][0] == 10


@pytest.mark.parametrize("mixed", [False, True])
def test_database_path_keeps_native_copy_hook_and_dependencies(mixed):
    source = cells(mixed=mixed)
    source._filename = Path("snap")
    source.gas["mNeutral"]
    fork = isolated_root(source)
    assert fork.filename == source.filename
    assert fork.gas["mNeutral"][0] == 2
    assert fork.gas.is_derived_array("mNeutral")
    fork.gas["mass"][0] *= 2
    assert fork.gas["mNeutral"][0] == 4
    assert source.gas["mNeutral"][0] == 2


@pytest.mark.parametrize("mixed", [False, True])
def test_forgetting_warm_intermediate_invalidates_cached_dependents(mixed):
    s = cells(mixed=mixed)
    g = s.gas
    g["mH"]
    assert g["mNeutral"][0] == 2
    owner = g if mixed else s
    del owner["mH"]
    g["mass"][0] *= 2
    assert g["mNeutral"][0] == 4


@pytest.mark.parametrize("first", ["all", "gas", "dm", "star"])
def test_parent_cached_native_family_recipe_is_not_a_stored_column(first):
    source = cells()
    source["pos"][:, 0] = np.arange(1, len(source) + 1)
    parent = source.gas["r"]
    s = with_gas_fields(source)
    assert "r" in s.gas.derivable_keys() and "r" not in s.gas.loadable_keys()
    view = s if first == "all" else getattr(s, first)
    np.testing.assert_allclose(view["r"], view["x"])
    np.testing.assert_allclose(s["r"], source["x"])
    s.gas["x"][0] = 7
    assert s["r"][0] == 7 and parent[0] == 1


@pytest.mark.parametrize("key", ["model_id", "model_scalar"])
@pytest.mark.parametrize("warm", [False, True])
def test_particle_samples_cannot_treat_a_cached_model_as_stored(key, warm):
    class Model(SimSnap):
        pass

    @Model.derived_array
    def model_id(s):
        return np.arange(len(s), dtype=np.int64)

    @Model.derived_array
    def model_scalar(s):
        return s["mass"] * 0.25

    parent = cells(cls=Model)
    if warm:
        parent[key]
    calc = ParticleSample([1], id_field=key) if key == "model_id" else ParticleSample([10], fields={key: "Msol"})
    for sim in (parent, isolated_root(parent), with_gas_fields(parent)):
        with pytest.raises(KeyError, match=key):
            calc(sim)
        # A general request can still use the same recipe in every fork.
        sim[key]
        assert sim.is_derived_array(key)
        with pytest.raises(KeyError, match=key):
            calc(sim)
    assert "mNeutral" not in isolated_root(parent).derivable_keys()


@pytest.mark.parametrize("field", ["shape", "unit", "unitless", "compatible"])
@pytest.mark.parametrize("stars_first", [False, True])
def test_forked_selection_keeps_incompatible_sibling_columns_separate(field, stars_first):
    source = cells(cls=SimSnap)
    source.gas["extra"] = SimArray([4.0, 5.0, 6.0], "kpc")
    value = [[7.0, 8.0]] if field == "shape" else [7.0]
    other = {"unit": "Msol", "compatible": "pc", "shape": "kpc", "unitless": None}[field]
    source.star["extra"] = SimArray(value, other)
    s = with_gas_fields(source[[0, int(source.star.get_index_list(source)[0])]])
    for view in [s.star, s.gas] if stars_first else [s.gas, s.star]:
        view["extra"]
    if field == "compatible":
        np.testing.assert_allclose(s["extra"].in_units("kpc"), [4.0, 0.007])
    else:
        assert "extra" not in s.keys()
        with pytest.raises(KeyError):
            s["extra"]
        np.testing.assert_allclose(s.gas["extra"].in_units("kpc"), [4.0])
        np.testing.assert_allclose(s.star["extra"], value)
        if other is None:
            assert not units.has_unit(s.star["extra"])
        else:
            assert s.star["extra"].units == source.star["extra"].units
    np.testing.assert_array_equal(s["iord"], [10, source.star["iord"][0]])
