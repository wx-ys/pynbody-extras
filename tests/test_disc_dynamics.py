"""Rotation, epicyclic response, Toomre stability and spherical anisotropy on Bin1D."""

import numpy as np
import pynbody
import pytest
from native_helpers import require_native
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.calculate import Bin1D, CalculatorBase, Pipeline
from pynbodyext.calculate.store.base import InMemoryResultStore, ValueCodec
from pynbodyext.filters import FamilyFilter
from pynbodyext.properties import RotationCurve, ToomreQ, VelocityAnisotropy, epicyclic_frequency
from pynbodyext.transforms import ShiftPosTo

G = units.G.in_units("kpc km^2 s^-2 Msol^-1")


def rings():
    return Bin1D("rxy", edges=[0, 2, 4, 6])


@pytest.fixture
def disk():
    sim = pynbody.new(gas=3, star=6, dm=2)
    sim["pos"].units, sim["mass"].units, sim["vel"].units = "kpc", "Msol", "km s^-1"
    sim.dm["pos"][:] = [[0, 0, 0], [0, 0, 4]]
    sim.dm["mass"][:] = [1e10, 3e10]
    sim.gas["x"][:] = [1, 3, 5]
    sim.gas["mass"][:] = 1e7
    sim.gas["cs"] = SimArray([12000.0, 6000.0, 8000.0], "m s^-1")
    sim.star["pos"][:] = [[1, 0, 0], [-1, 0, 0], [3, 0, 0], [0, -3, 0], [0, 5, 0], [0, -5, 0]]
    sim.star["vel"][:] = [[10, 70, 0], [10, -90, 0], [4, 70, 0], [70, 4, 0], [-90, 2, 0], [90, 2, 0]]
    sim.star["mass"][:] = np.array([1, 3, 2, 2, 2, 2]) * 1e7
    return sim


def test_rotation_includes_unbinned_interior_and_excludes_spherical_midpoint_ties(disk):
    profile = RotationCurve(Bin1D("rxy", edges=[2, 4, 6]))(disk)
    np.testing.assert_allclose(profile["radius"].in_units("kpc"), [3, 5])
    mass = np.array([1e10 + 5e7, 4e10 + 1e8])
    np.testing.assert_allclose(profile["enclosed_mass"], mass)
    expected = np.sqrt(G * mass / [3, 5])
    np.testing.assert_allclose(profile["v_circ"].in_units("km s^-1"), expected)
    np.testing.assert_allclose(profile["omega"].in_units("km s^-1 kpc^-1"), expected / [3, 5])


@pytest.mark.parametrize(("unit", "center"), [("pc", 19.0), ("Mpc", 4.0), ("kpc a h^-1", 5.0)])
def test_native_midpoint_excludes_ties_before_physical_conversion(unit, center):
    sim = pynbody.new(star=2)
    sim.properties.update(a=0.35, h=0.678)
    sim["pos"] = SimArray([[np.nextafter(center, 0), 0, 0], [center, 0, 0]], unit)
    sim["mass"] = SimArray([1.0, 3.0], "Msol")
    sim["vel"].units = "km s^-1"
    bins = Bin1D("rxy", edges=[center - 1, center + 1])
    for calc in (RotationCurve(bins), ToomreQ(bins)):
        np.testing.assert_array_equal(calc(sim)["enclosed_mass"], [1.0])


@pytest.mark.parametrize("nphi", [5, 8, 32])
def test_midplane_azimuth_sampling_matches_signed_force_and_column_replay(nphi):
    require_native()
    # At R=1 the four cardinal probes all feel outward forces. Between them
    # gravity points inward, so both clipping and averaging speeds would bias the result.
    xyz = np.array([[0, 0, 0], [1.2, 0, 0], [0, 1.2, 0], [-1.2, 0, 0], [0, -1.2, 0]])
    m = np.array([1e10, 1e9, 1e9, 1e9, 1e9])
    sim = pynbody.new(dm=len(m))
    sim["pos"] = SimArray(xyz * 1000, "pc")
    sim["mass"] = SimArray(m, "Msol")
    grid = Bin1D("rxy", edges=[0, 2000, 4000, 6000])
    base = {"method": "midplane", "softening": "100 pc"}
    curve = RotationCurve(grid, nphi=nphi, **base)
    column = grid.queries.rotation_curve(nphi=nphi, **base).v_circ
    default = RotationCurve(grid, **base)
    assert default.signature_key == RotationCurve(grid, nphi=4, **base).signature_key
    assert curve.signature_key != default.signature_key
    assert column != grid.queries.rotation_curve(**base).v_circ
    phi = np.linspace(0, 2 * np.pi, nphi, endpoint=False)
    directions = np.column_stack((np.cos(phi), np.sin(phi), np.zeros_like(phi)))
    expected = []
    for r in (1, 3, 5):
        dx = r * directions[:, None, :] - xyz[None, :, :]
        inward = np.sum(dx * directions[:, None, :], axis=2)
        force = G * np.sum(m * inward / (np.sum(dx**2, axis=2) + 0.1**2) ** 1.5, axis=1)
        if r == 1:
            assert force.min() < 0 < force.mean()
        expected.append(np.sqrt(r * force.mean()))
    result = CalculatorBase.from_key(curve.signature_key)(sim)
    np.testing.assert_allclose(result["v_circ"], expected, rtol=2e-12)
    np.testing.assert_allclose(CalculatorBase.from_key(grid[column].signature_key)(sim), expected, rtol=2e-12)
    shared = Pipeline({"sparse": default, "dense": curve, "column": grid[column]})(sim)
    np.testing.assert_allclose(shared["dense"]["v_circ"], expected, rtol=2e-12)
    np.testing.assert_allclose(shared["column"], expected, rtol=2e-12)
    assert np.isnan(shared["sparse"]["v_circ"][0])
    if nphi == 8:
        # A 45-degree rotation permutes these eight directions.
        sim["pos"][:] = np.asarray(sim["pos"]) @ (np.array([[1, 1, 0], [-1, 1, 0], [0, 0, np.sqrt(2)]]) / np.sqrt(2))
        np.testing.assert_allclose(curve(sim)["v_circ"], expected, rtol=2e-12)
        assert default(sim)["v_circ"][0] > 0


def test_midplane_azimuth_sampling_rejects_only_sampled_coincidences():
    require_native()
    sim = pynbody.new(dm=2)
    sim["pos"] = SimArray([[0, 0, 0], [19 / np.sqrt(2), 19 / np.sqrt(2), 0]], "pc")
    sim["mass"] = SimArray([1e10, 1e8], "Msol")
    axis = Bin1D("rxy", edges=[18, 20])
    with pytest.raises(ValueError, match="softening"):
        RotationCurve(axis, method="midplane", nphi=8)(sim)
    for count in (4, 7):
        data = RotationCurve(axis, method="midplane", nphi=count)(sim)
        assert np.isfinite(data["v_circ"]).all()


@pytest.mark.parametrize("count", [True, 3, 4.5, None])
def test_midplane_azimuth_sampling_validation_is_shared(count):
    grid = rings()
    for make in (lambda **kw: RotationCurve(grid, **kw), grid.queries.rotation_curve):
        with pytest.raises((TypeError, ValueError), match="nphi"):
            make(method="midplane", nphi=count)
        with pytest.raises(ValueError, match="midplane"):
            make(method="spherical", nphi=8)


def test_unsoftened_midplane_detects_particle_at_native_sample():
    require_native()
    sim = pynbody.new(star=2)
    sim["pos"] = SimArray([[19.0, 0, 0], [19.0, 0, 0]], "pc")
    sim["mass"] = SimArray([1.0, 3.0], "Msol")
    with pytest.raises(ValueError, match="softening"):
        RotationCurve(Bin1D("rxy", edges=[18, 20]), method="midplane")(sim)


@pytest.mark.parametrize("slope", [-0.5, 0.0, 1.0])
def test_epicyclic_power_laws_on_unequal_centers(slope):
    r = np.array([0.1, 0.3, 2.0, 8.0, 30.0])
    v = 70 * r**slope
    values = epicyclic_frequency(SimArray(1e3 * r, "pc"), SimArray(1e3 * v, "m s^-1"))
    np.testing.assert_allclose(values.in_units("km s^-1 kpc^-1"), np.sqrt(2 * (1 + slope)) * v / r)


def test_marginally_stable_constant_angular_momentum_is_exact_zero():
    radius = np.array([0.1, 0.3, 1.0, 3.0, 5.0, 8.0])
    np.testing.assert_array_equal(epicyclic_frequency(radius, 100.0 / radius), np.zeros_like(radius))


def test_identical_radial_streams_have_no_spurious_dispersion():
    sim = pynbody.new(star=100)
    sim["pos"] = SimArray(np.tile([1.0, 0.0, 0.0], (100, 1)), "kpc")
    sim["mass"] = SimArray(np.ones(100), "Msol")
    sim["vel"] = SimArray(np.tile([0.1, 0.0, 1.0], (100, 1)), "km s^-1")
    data = VelocityAnisotropy(Bin1D("r", edges=[0.5, 1.5]))(sim)
    assert np.isnan(data["beta"][0])
    assert data["sigma_r"][0] == 0


def test_circular_stream_projection_noise_cannot_define_radial_dispersion():
    n = 120
    phase = np.linspace(0, 2 * np.pi, n, endpoint=False)
    x, y = np.cos(phase), np.sin(phase)
    sim = pynbody.new(star=n)
    sim["pos"] = SimArray(np.c_[x, y, np.zeros(n)], "kpc")
    sim["vel"] = SimArray(np.c_[-100 * y, 100 * x, np.arange(n)], "km s^-1")
    sim["mass"] = SimArray(np.ones(n), "Msol")
    beta = VelocityAnisotropy(Bin1D("r", edges=[0, 2]))(sim)
    assert np.isnan(beta["beta"][0])
    assert beta["sigma_r"][0] == 0
    assert ToomreQ(Bin1D("rxy", edges=[0, 2]))(sim)["sigma_r"][0] == 0
    # A tiny resolved radial velocity on the x axis is not cancellation.
    sim["vx"][0] = 1e-15
    assert VelocityAnisotropy(Bin1D("r", edges=[0, 2]))(sim)["sigma_r"][0] > 0


def test_epicyclic_undefined_and_unstable_regions_stay_missing():
    val = epicyclic_frequency([1, 2, 3, 4, 5, 6, 7, 8], [1.0, 1.0, np.nan, 0.0, 8.0, np.nan, 10.0, 1.0])
    np.testing.assert_allclose(val[:2], np.sqrt(2) / np.array([1, 2]))
    assert np.isnan(val[2:]).all()
    with pytest.raises(ValueError):
        epicyclic_frequency([1, 1], [10, 20])
    with pytest.raises(ValueError):
        epicyclic_frequency([1, 2], [-10, 20])
    with pytest.raises(units.UnitsException):
        epicyclic_frequency(SimArray([1, 2], "Gyr"), [1, 2])


def test_midplane_signed_gravity_and_spherical_point_mass_agree_for_plummer_limit(disk):
    require_native()
    point = disk.dm[:1]
    data = RotationCurve(rings(), method="midplane", softening="500 pc")(point)
    r = np.array([1, 3, 5])
    np.testing.assert_allclose(data["v_circ"], np.sqrt(G * 1e10 * r**2 / (r**2 + 0.25) ** 1.5))
    # A far off-plane mass exerts a vertical force too, which cannot support a circular orbit.
    result = RotationCurve(rings(), method="midplane")(disk.dm[1:])
    np.testing.assert_allclose(result["v_circ"], np.sqrt(G * 3e10 * r**2 / (r**2 + 16) ** 1.5))
    # A massive outer ring pulls outward near the center.
    ring = pynbody.new(dm=100)
    angle = np.linspace(0, 2 * np.pi, len(ring), endpoint=False)
    ring["pos"] = SimArray(10 * np.c_[np.cos(angle), np.sin(angle), np.zeros_like(angle)], "kpc")
    ring["mass"] = SimArray(np.ones(len(ring)), "Msol")
    out = RotationCurve(rings(), method="midplane", softening=0.01)(ring)
    assert np.isnan(out["v_circ"]).all()


def test_disk_q_for_gas_and_stars_with_separate_gravitating_population(disk):
    bins = rings()
    curve = RotationCurve(bins).filter(FamilyFilter("dm"))
    pipeline = Pipeline(
        {
            "stars": ToomreQ(bins, rotation_curve=curve),
            "gas": ToomreQ(bins, rotation_curve=curve, family="gas"),
            "curve": curve,
        }
    )
    replay = CalculatorBase.from_key(pipeline.signature_key)
    store = InMemoryResultStore()
    pipeline.run(disk, store=store)
    saved = replay.run(disk, store=store)
    assert saved.from_store
    codec = ValueCodec(portable_only=True)
    out = codec.decode(codec.encode(saved.value))
    stars, gas = out["stars"], out["gas"]
    np.testing.assert_array_equal(stars["count"], [2, 2, 2])
    np.testing.assert_array_equal(gas["count"], [1, 1, 1])
    np.testing.assert_allclose(stars["v_phi"], [85, 70, 90])
    np.testing.assert_allclose(stars["sigma_r"], [np.sqrt(75), 4, 2])
    area = np.pi * np.array([4, 12, 20])
    np.testing.assert_allclose(stars["surface_density"].in_units("Msol kpc^-2"), 4e7 / area)
    np.testing.assert_allclose(gas["sound_speed"], [12, 6, 8])
    kappa = np.asarray(out["curve"]["kappa"])
    np.testing.assert_allclose(
        stars["Q"].in_units("1"), np.array([np.sqrt(75), 4, 2]) * kappa * area / (3.36 * G * 4e7)
    )
    np.testing.assert_allclose(gas["Q"], np.array([12, 6, 8]) * kappa * area / (np.pi * G * 1e7))
    np.testing.assert_allclose(out["curve"]["enclosed_mass"], [1e10, 1e10, 4e10])
    same = ToomreQ(bins)(disk)
    np.testing.assert_allclose(same["v_circ"], RotationCurve(bins)(disk)["v_circ"])


def test_external_rotation_units_stability_and_empty_tracer(disk):
    disk.properties.update(a=0.5, h=0.25)
    disk["pos"].units = "kpc a h^-1"
    calc = ToomreQ(rings(), rotation_curve=SimArray([100000.0, 100000.0, 100000.0], "m s^-1"))
    result = CalculatorBase.from_key(calc.signature_key)(disk)
    np.testing.assert_allclose(result["kappa"], np.sqrt(2) * 100 / np.array([2, 6, 10]))
    np.testing.assert_allclose(result["surface_density"], 4e7 / (np.pi * np.array([16, 48, 80])))
    out = calc(disk.dm)
    assert np.isnan(out["Q"]).all()
    np.testing.assert_allclose(out["mass"], 0)
    unstable = ToomreQ(rings(), rotation_curve=[100, 100 / 9, 4])(disk)
    assert np.all(unstable["kappa_squared"] < 0)
    assert np.isnan(unstable["Q"]).all()


def test_beta_removes_streaming_and_distinguishes_axis_from_origin():
    sim = pynbody.new(dm=7)
    sim["pos"] = SimArray([[1, 0, 0]] * 4 + [[0, 0, 1], [0, 0, 1], [0, 0, 0]], "kpc")
    sim["mass"] = SimArray(np.ones(7), "Msol")
    sim["vel"] = SimArray(
        [[2, 11, 0], [-2, 9, 0], [2, 9, 0], [-2, 11, 0], [0, 10, 2], [0, 10, -2], [100, 50, 1]], "km s^-1"
    )
    out = VelocityAnisotropy(Bin1D("r", edges=[0, 1, 2]))(sim)
    np.testing.assert_array_equal(out["count"], [0, 6])
    np.testing.assert_allclose(out["sigma_r"], [np.nan, 2])
    np.testing.assert_allclose(out["sigma_phi"], [np.nan, np.sqrt(4 / 6)])
    np.testing.assert_allclose(out["beta"], [np.nan, 1 - 1 / 12])
    sim["vel"][:] = 0
    assert np.isnan(VelocityAnisotropy(Bin1D("r", edges=[0, 1, 2]))(sim)["beta"]).all()


def test_empty_bins_and_r_zero_exclude_undefined_directions(disk):
    disk.star["pos"][:2] = 0
    data = ToomreQ(rings(), rotation_curve=[1, 2, 3])(disk)
    assert data["mass"][0] == 4e7 and data["count"][0] == 2
    assert np.isnan(data["sigma_r"][0]) and np.isnan(data["Q"][0])
    assert data["kinematic_count"][0] == 0


@pytest.mark.parametrize(
    "factory",
    [
        lambda: RotationCurve(Bin1D("x", edges=[0, 2])),
        lambda: ToomreQ(Bin1D("r", edges=[0, 2])),
        lambda: VelocityAnisotropy(rings()),
        lambda: ToomreQ(rings(), family="dm"),
        lambda: ToomreQ(rings(), rotation_curve=[10, 20]),
        lambda: ToomreQ(rings(), rotation_curve=RotationCurve(Bin1D("rxy", edges=[1, 3, 5, 7]))),
        lambda: RotationCurve(rings().filter(FamilyFilter("star"))),
        lambda: RotationCurve(rings().transform(ShiftPosTo(np.zeros(3)))),
        lambda: RotationCurve(Bin1D("r", edges=SimArray([0, 2], "pc"))),
        lambda: RotationCurve(rings(), method="foo"),
        lambda: RotationCurve(rings(), softening=0.4),
        lambda: RotationCurve(rings(), method="midplane", softening=-1),
    ],
)
def test_invalid_axis_configuration_and_misaligned_gravity(disk, factory):
    with pytest.raises(ValueError):
        factory()(disk)


def test_gas_requires_sound_speed_explicitly(disk):
    with pytest.raises(KeyError):
        ToomreQ(rings(), family="gas", sound_speed_field="unknown")(disk)


def test_real_halo_radii_and_radial_membership(subfind):
    halo = subfind.halos()[0]
    bins = Bin1D("r", nbins=5)
    data = RotationCurve(bins)(halo)
    radial = halo["r"].in_units("kpc")
    mass = halo["mass"].in_units("Msol").astype(float)
    expected = [np.sum(mass[np.asarray(radial) < x]) for x in np.asarray(data["radius"])]
    np.testing.assert_allclose(data["enclosed_mass"], expected, rtol=1e-6)
    profile = VelocityAnisotropy(bins)(halo)
    assert profile["count"].sum() == len(halo)
