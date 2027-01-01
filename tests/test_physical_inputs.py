"""Independent physical controls for scalar conversion, column validity and apertures."""

import numpy as np
import pynbody
import pytest
from native_helpers import require_native
from pynbody.array import SimArray

from pynbodyext import properties as p
from pynbodyext.analysis.catalogues.environment import neighbour_density
from pynbodyext.calculate import Bin1D, CalculatorBase, ConstantProperty, InMemoryResultStore
from pynbodyext.extensions.posts.kinematics import KinematicsPost
from pynbodyext.filters import Sphere


def wrapped(value, unit, *, mask=False, sim=None):
    return np.ma.array(SimArray(value, unit, sim=sim), mask=mask)


def particles():
    sim = pynbody.new(gas=2)
    sim["pos"].units, sim["vel"].units, sim["mass"].units = "kpc", "km s^-1", "Msol"
    sim["pos"][:] = [[0.25, 0.25, 0], [1.5, 0.25, 0]]
    sim["vz"][:] = [-5, 5]
    sim["mass"][:] = [1, 3]
    return sim


def cube(v=0.0):
    grid = Bin1D("x", edges=[0, 1, 2]) @ Bin1D("y", edges=[0, 1])
    return p.PPVCube(grid, [-10, 0, 10], systemic_velocity=v)


@pytest.mark.parametrize("kind", ["literal", "calculator", "callable"])
def test_velocity_and_radius_preserve_units_through_resolution(kind):
    sim = particles()

    def provide(value):
        if kind == "calculator":
            return ConstantProperty(value)
        if kind == "callable":
            return lambda sim: value
        return value

    measured = cube(provide(wrapped(5000.0, "m s^-1")))
    selected = p.ParamSum("mass").filter(Sphere(provide(wrapped(1000.0, "pc"))))
    assert selected(sim) == 1
    data = measured(sim)
    assert float(data["systemic_velocity"]) == 5
    np.testing.assert_array_equal(p.ppv_spectrum(data), [1, 3])
    if kind != "callable":
        store = InMemoryResultStore()
        first = measured.run(sim, store=store)
        replay = CalculatorBase.from_key(measured.signature_key)
        cached = replay.run(sim, store=store)
        assert cached.from_store and first.store_ref == cached.store_ref
        for output in (cached.value, replay(sim)):
            np.testing.assert_array_equal(p.ppv_spectrum(output), [1, 3])
        assert CalculatorBase.from_key(selected.signature_key)(sim) == 1


def test_plain_parameters_cannot_reuse_the_previous_ppv_measurement(monkeypatch):
    sim, store = particles(), InMemoryResultStore()
    with monkeypatch.context() as previous:
        previous.setattr(p.PPVCube, "signature_version", 0)
        old = cube().run(sim, store=store)
    new = cube().run(sim, store=store)
    assert not new.from_store and old.store_ref != new.store_ref
    assert cube().run(sim, store=store).from_store
    assert store.fetch(old.store_ref).value["systemic_velocity"] == 0


def test_duration_and_observation_time_replay_in_gyr():
    stars = pynbody.new(star=2)
    stars["massform"] = SimArray([1e8, 2e8], "Msol")
    stars["tform"] = SimArray([0.92, 0.98], "Gyr")
    for window, now in ((wrapped(100, "Myr"), 1.0), (0.1, wrapped(1000, "Myr"))):
        calc = p.StarFormationRate(window, now=now)
        for rate in (calc, CalculatorBase.from_key(calc.signature_key)):
            assert float(rate(stars).in_units("Msol yr^-1")) == pytest.approx(3)


@pytest.mark.parametrize("hidden", [1.0, 5000.0])
def test_unavailable_scalar_never_chooses_measurement_or_creates_cache_entry(hidden):
    sim = particles()
    missing = np.ma.array(hidden, mask=True)
    store = InMemoryResultStore()
    for calc in (
        cube(missing),
        p.ParamSum("mass").filter(Sphere(missing)),
        p.StarFormationRate(missing, now=1.0),
        p.StarFormationRate(0.1, now=missing),
    ):
        with pytest.raises(ValueError, match="mask"):
            calc.run(sim, store=store)
    assert not store.list_refs()


@pytest.mark.parametrize("hidden", [False, True])
def test_aperture_membership_must_be_known_even_after_binding(hidden):
    sim = particles()
    plan = cube()
    result = plan(sim)
    selected = np.ma.array([[True], [hidden]], mask=[[False], [True]])
    for fn in (p.ppv_spectrum, lambda data, mask: p.position_velocity(data, "x", mask)):
        with pytest.raises(ValueError, match="mask"):
            fn(result, selected)
    for calc in (plan.spectrum(selected), plan.position_velocity("x", selected)):
        for recipe in (calc, CalculatorBase.from_key(calc.signature_key)):
            with pytest.raises(ValueError, match="mask"):
                recipe(sim)
    np.testing.assert_array_equal(plan.spectrum(np.ma.array([[True], [False]], mask=False))(sim), [1, 0])


def test_shock_and_density_use_the_units_of_the_wrapped_data():
    up = {"rho": 1e-24, "pressure": wrapped(6e-16, "Pa"), "temp": 100.0, "vel": wrapped([3000, 0, 0], "m s^-1")}
    down = {"rho": 3e-24, "pressure": 66e-15, "temp": 1100 / 3, "vel": wrapped([1000, 0, 0], "m s^-1")}
    jump = p.shock_jumps(up, down, [1, 0, 0], frame="box")
    assert jump["consistent"] and jump["mach"] == pytest.approx(3)
    assert float(jump["velocity_drop"]) == pytest.approx(2)
    xyz = wrapped([[0, 0, 0], [1000, 0, 0]], "pc")
    field = neighbour_density(xyz, 1)
    np.testing.assert_allclose(field["distance"], 1)
    np.testing.assert_allclose(field["number_density"], 3 / (4 * np.pi))
    xyz.mask[1, 0] = True
    with pytest.raises(ValueError, match="mask"):
        neighbour_density(xyz, 1)
    with pytest.raises(ValueError, match="mask"):
        p.shock_jumps(up, {**down, "vel": [np.ma.masked, 0, 0]}, [1, 0, 0], frame="box")


def test_circular_frequency_preserves_units_and_breaks_at_unknown_speeds():
    radii = wrapped([1000, 2000, 4000], "pc")
    speeds = wrapped([10000, 20000, 40000], "m s^-1")
    np.testing.assert_allclose(p.epicyclic_frequency(radii, speeds), 20)
    speeds.mask[1] = True
    for hidden in (20.0, 2e6):
        speeds.data[1] = hidden
        assert np.isnan(p.epicyclic_frequency(radii, speeds)).all()
    radii.mask[2] = True
    with pytest.raises(ValueError, match="mask"):
        p.epicyclic_frequency(radii, speeds)


def test_indexed_centre_and_promoted_scalar_choose_the_correct_members():
    sim = pynbody.new(star=3)
    sim["pos"].units, sim["mass"].units = "kpc", "Msol"
    sim["x"][:] = [0.5, 1.5, 2.5]
    sim["mass"][:] = [1, 2, 4]
    sim["tracer"] = SimArray([1000, 0, 0], "pc")
    centre = sim[[0, 1, 2]]["tracer"]
    total = p.ParamSum("mass")
    assert total.filter(Sphere(0.75, cen=centre))(sim) == 3
    sim["x"][:] = [0.05, 0.1000000005, 0.2]
    radius = SimArray(100, "pc", dtype=np.float32)
    selection = total.filter(Sphere(radius))
    assert selection(sim) == CalculatorBase.from_key(selection.signature_key)(sim) == 1
    sim["pos"].units = "pc"
    sim["x"][:] = [500, 1500, 2500]
    assert total.filter(Sphere(SimArray(2**-10, "Mpc", dtype=np.float16)))(sim) == 1


def test_source_calibration_survives_replay_in_another_epoch():
    source, target = particles(), particles()
    source.properties["a"], target.properties["a"] = 0.5, 1.0
    target["pos"][:] = [[0.05, 0, 0], [0.15, 0, 0]]
    for unit in ("kpc", "kpc a"):
        target["pos"].units = unit
        radius = SimArray(0.2, "kpc a", sim=source)
        calc = p.ParamSum("mass").filter(Sphere(radius))
        assert calc(target) == CalculatorBase.from_key(calc.signature_key)(target) == 1


def test_detached_kinematics_freezes_physical_values_and_known_labels():
    post = KinematicsPost(apertures=wrapped([500, 1000], "pc"), systemic_velocity=wrapped(5000, "m s^-1"))
    assert post.apertures == (0.5, 1.0) and post.systemic_velocity == 5.0
    for key, data in (("systemic_velocity", 0), ("apertures", [1, 2]), ("bin_num", [[1]]), ("psf", [[1]])):
        with pytest.raises(ValueError, match="mask"):
            KinematicsPost(**{key: np.ma.array(data, mask=True)})


@pytest.mark.parametrize("size", [2, 33])
def test_aperture_epoch_survives_axis_freezing_and_replay(size):
    source, target = particles(), particles()
    source.properties["a"], target.properties["a"] = 0.5, 1.0
    radii = SimArray(np.arange(1, size + 1.0), "kpc a", sim=source)
    area = Bin1D("x", edges=[-2, 2]) @ Bin1D("y", edges=[-2, 2])
    calc = p.ProjectedKinematics(area, apertures=radii)
    radii[:] = -1
    for recipe in (calc, CalculatorBase.from_key(calc.signature_key)):
        np.testing.assert_allclose(recipe(target)["apertures"]["radius"], np.arange(1, size + 1.0) * 0.5)


def test_binding_energy_and_catalogue_cut_share_physical_parameters():
    require_native()
    sim = particles()
    sim["pos"][:] = [[0, 0, 0], [1, 0, 0]]
    sim["vel"][:] = [[1, 0, 0], [-1, 0, 0]]
    sim["mass"][:] = 1e6
    group = p.ParticleClumps(1.5, binding=True, softening=wrapped(100, "pc"))
    calc = p.ClumpCatalogue(group, min_mass=wrapped(3000, "1e3 Msol"))
    expected = p.SelfBinding(softening=0.1)(sim)
    for recipe in (calc, CalculatorBase.from_key(calc.signature_key)):
        result = recipe(sim)
        assert result["total_energy"][0] < 0
        np.testing.assert_allclose(result["total_energy"][0], expected["total"])
        assert not result["selected"][0] and "min_mass" in result["reasons"][0]
