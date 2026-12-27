"""Line-of-sight moments, radial diagnostics and spatial mixing in one frame."""

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray

from pynbodyext.calculate import Bin1D, CalculatorBase, Pipeline
from pynbodyext.calculate.store.base import InMemoryResultStore, ValueCodec
from pynbodyext.filters import FamilyFilter
from pynbodyext.properties import ProjectedKinematics, combine_kinematics, gas_projection_image
from pynbodyext.transforms import AlignVec


@pytest.fixture
def stars():
    sim = pynbody.new(star=6)
    sim["pos"].units, sim["vel"].units, sim["mass"].units = "kpc", "km s^-1", "Msol"
    sim["pos"][:] = [[-1, 0, 0], [-1, 0, 0], [1, 0, 0], [1, 0, 0], [0, -1, 0], [0, 1, 0]]
    sim["vz"][:] = [-12, -8, 8, 12, 0, 0]
    sim["mass"][:] = 1
    return sim


def grid():
    return Bin1D("x", edges=[-1.5, -0.5, 0.5, 1.5]) @ Bin1D("y", edges=[-1.5, -0.5, 0.5, 1.5])


@pytest.mark.parametrize("size", [16, 17])
def test_aperture_replay_across_inline_limit(stars, size):
    radii = SimArray(300.0 * np.arange(1, size + 1), "pc")
    calc = ProjectedKinematics(grid(), apertures=radii)
    key = calc.signature_key
    radii[:] = -1
    restored = CalculatorBase.from_key(key)
    assert restored.signature_key == key == calc.signature_key
    if size == 16:
        assert isinstance(restored.apertures, SimArray)
    expected = 0.3 * np.arange(1, size + 1)
    for recipe in (calc, restored):
        apertures = recipe(stars)["apertures"]
        np.testing.assert_allclose(apertures["radius"].in_units("kpc"), expected)
        # Four occupied unit pixels all lie at radius 1 kpc.
        np.testing.assert_allclose(apertures["covered_area"].in_units("kpc^2"), np.where(expected < 1, 0, 4))


@pytest.mark.parametrize("size", [32, 33])
def test_float32_aperture_boundary_is_independent_of_recipe_size(stars, size):
    # In float32 the first aperture is exactly 1 kpc after conversion.
    radii = SimArray(np.arange(1, size + 1) * 0.01, "100 kpc", dtype=np.float32)
    calc = ProjectedKinematics(grid(), apertures=radii)
    for recipe in (calc, CalculatorBase.from_key(calc.signature_key)):
        apertures = recipe(stars)["apertures"]
        assert apertures["radius"].in_units("kpc")[0] == 1.0
        assert apertures["covered_area"].in_units("kpc^2")[0] == 4.0


def test_rotation_apertures_and_physical_areas(stars):
    data = ProjectedKinematics(grid(), apertures=[0.25, "1 kpc", "2000 pc"], axis_ratio=0.5)(stars)
    np.testing.assert_allclose(data["velocity"].in_units("km s^-1")[:, 1], [-10, np.nan, 10])
    np.testing.assert_allclose(data["dispersion"].in_units("km s^-1")[:, 1], [2, np.nan, 2])
    np.testing.assert_allclose(data["v_rms"][:, 1], [np.sqrt(104), np.nan, np.sqrt(104)])
    np.testing.assert_allclose(data["weight"].in_units("Msol")[:, 1], [2, 0, 2])
    np.testing.assert_array_equal(data["count"][1], [1, 0, 1])
    apertures = data["apertures"]
    np.testing.assert_allclose(apertures["radius"].in_units("kpc"), [0.25, 1, 2])
    np.testing.assert_allclose(apertures["covered_area"].in_units("kpc^2"), [0, 2, 4])
    np.testing.assert_allclose(apertures["lambda_r"], [np.nan, 10 / np.sqrt(104), 10 / np.sqrt(104)])
    np.testing.assert_allclose(apertures["v_over_sigma"], [np.nan, 5, 5])
    np.testing.assert_allclose(apertures["photometric_pa_deg"], [np.nan, 0, 0], atol=1e-10)
    np.testing.assert_allclose(apertures["kinematic_pa_deg"], [np.nan, np.nan, 0], atol=1e-10)
    np.testing.assert_allclose(apertures["misalignment_deg"], [np.nan, np.nan, 0], atol=1e-10)
    rotated = ProjectedKinematics(grid(), apertures=[1], axis_ratio=0.5, pa_deg=90)(stars)
    assert rotated["apertures"]["photometric_pa_deg"][0] == pytest.approx(90)
    assert np.isnan(rotated["apertures"]["lambda_r"][0])


def test_misalignment_zero_gradient_and_isotropic_light(stars):
    stars["vz"][:] = [0, 0, 0, 0, -10, 10]
    aperture = ProjectedKinematics(grid())(stars)["apertures"]
    assert aperture["kinematic_pa_deg"][0] == pytest.approx(90)
    assert aperture["misalignment_deg"][0] == pytest.approx(90)
    assert aperture["lambda_r"][0] == pytest.approx(1)
    assert np.isnan(aperture["v_over_sigma"][0])
    stars["mass"][-2:] = 2
    stars["vz"][:] = 5
    aperture = ProjectedKinematics(grid())(stars)["apertures"]
    for key in ("kinematic_pa_deg", "photometric_pa_deg", "misalignment_deg"):
        assert np.isnan(aperture[key][0])


def test_custom_light_and_band_use_linear_weights(stars):
    stars["light"] = SimArray([1, 3, 0, 0, 1, 1], "erg s^-1")
    result = ProjectedKinematics(grid(), weight_field="light")(stars)
    assert float(result["velocity"][0, 1]) == -9
    assert float(result["dispersion"][0, 1]) == pytest.approx(np.sqrt(3))
    assert result["count"][2, 1] == 2 and np.isnan(result["velocity"][2, 1])
    assert float(result["weight"].in_units("W")[0, 1]) == pytest.approx(4e-7)
    stars["V_mag"] = SimArray([0, 2.5, 0, 0, 0, 0])
    band = ProjectedKinematics(grid(), band="V")(stars)
    assert float(band["weight"][0, 1]) == pytest.approx(1.1)
    assert float(band["velocity"][0, 1]) == pytest.approx((-12 - 0.8) / 1.1)
    with pytest.raises(ValueError, match="star"):
        ProjectedKinematics(grid(), band="V")(pynbody.new(gas=2))


def test_systemic_velocity_and_cosmological_units_survive_replay_and_storage(stars):
    stars.properties.update(a=0.5, h=0.25)
    stars["pos"].units = "kpc a h^-1"
    stars["vel"].units = "m s^-1"
    stars["vz"][:] = 1e12 + stars["vz"] * 1000
    stars["mass"].units = "Msol h^-1"
    calc = ProjectedKinematics(grid(), systemic_velocity="1e9 km s^-1", apertures=[2]).filter(FamilyFilter("star"))
    replay = CalculatorBase.from_key(calc.signature_key)
    assert replay.signature_key == calc.signature_key
    store = InMemoryResultStore()
    original = calc.run(stars, store=store)
    hit = replay.run(stars, store=store)
    assert hit.from_store and hit.store_ref == original.store_ref
    codec = ValueCodec(portable_only=True)
    result = codec.decode(codec.encode(hit.value))
    np.testing.assert_allclose(result["weight"][:, 1], [8, 0, 8])
    np.testing.assert_allclose(result["dispersion"][:, 1], [2, np.nan, 2])
    assert float(result["apertures"]["covered_area"][0]) == 16.0
    image = gas_projection_image(result, "velocity")
    np.testing.assert_allclose(image.data[1], [-10, np.nan, 10])
    np.testing.assert_allclose(image.x_edges, [-3, -1, 1, 3])


def test_two_sightlines_in_one_pipeline_do_not_leak(stars):
    pos, vel = stars["pos"].copy(), stars["vel"].copy()
    calc = ProjectedKinematics(grid())
    view = calc.transform(AlignVec(np.array([1.0, 0, 0])))
    data = Pipeline({"edge": view, "original": calc}).run(stars).value
    edge = data["edge"]
    np.testing.assert_allclose(edge["velocity"][edge["weight"] > 0], 0, atol=1e-12)
    np.testing.assert_allclose(data["original"]["velocity"][:, 1], [-10, np.nan, 10])
    np.testing.assert_allclose(stars["pos"], pos, atol=1e-12)
    np.testing.assert_allclose(stars["vel"], vel, atol=1e-12)


def test_psf_and_adaptive_groups_merge_first_and_second_moments_in_image_order(stars):
    raw = ProjectedKinematics(grid())(stars)
    blurred = combine_kinematics(raw, psf=[[1, 0, 1]])
    # Only the two opposite streams with internal dispersions of 2 mix here.
    assert blurred["weight"][1, 1] == pytest.approx(2)
    assert blurred["velocity"][1, 1] == pytest.approx(0)
    assert blurred["dispersion"][1, 1] == pytest.approx(np.sqrt(104))
    assert np.isnan(raw["velocity"][1, 1])
    labels = np.full((3, 3), -1)
    labels[1] = 10
    rebinned = combine_kinematics(raw, bin_num=labels)
    np.testing.assert_allclose(rebinned["weight"][:, 1], [2, 0, 2])
    np.testing.assert_allclose(rebinned["velocity"][:, 1], [0, np.nan, 0])
    np.testing.assert_allclose(rebinned["dispersion"][:, 1], [np.sqrt(104), np.nan, np.sqrt(104)])
    assert rebinned["apertures"]["lambda_r"][0] == pytest.approx(0)
    assert rebinned["apertures"]["covered_area"][0] == 2
    combined = combine_kinematics(raw, psf=[[1]], bin_num=labels)
    np.testing.assert_allclose(combined["dispersion"], rebinned["dispersion"])


def test_psf_keeps_small_dispersion_in_a_fast_stream(stars):
    stars["vz"][:] += 1e12
    data = ProjectedKinematics(grid())(stars)
    blurred = combine_kinematics(data, psf=[[1, 0, 1]])
    assert blurred["dispersion"][1, 1] == pytest.approx(np.sqrt(104))
    assert blurred["weight"].sum() == pytest.approx(4)


def test_mixing_accepts_compatible_units_on_detached_maps(stars):
    data = ProjectedKinematics(grid(), apertures=[1, 2])(stars)
    data["velocity"].convert_units("m s^-1")
    data["dispersion"].convert_units("cm s^-1")
    data["x_edges"].convert_units("pc")
    data["pixel_area"].convert_units("pc^2")
    data["apertures"]["radius"].convert_units("Mpc")
    restored = combine_kinematics(data, psf=[[1]])
    np.testing.assert_allclose(restored["velocity"].in_units("km s^-1")[:, 1], [-10, np.nan, 10])
    np.testing.assert_allclose(restored["dispersion"].in_units("km s^-1")[:, 1], [2, np.nan, 2])
    np.testing.assert_allclose(restored["apertures"]["radius"].in_units("kpc"), [1, 2])
    np.testing.assert_allclose(restored["apertures"]["covered_area"].in_units("kpc^2"), [4, 4])


def test_offset_psf_transfers_flux_in_the_image_direction_and_rejects_outside_groups(stars):
    data = ProjectedKinematics(grid())(stars)
    moved = combine_kinematics(data, psf=[[0], [0], [1]])
    np.testing.assert_allclose(moved["weight"][:, 2], [2, 0, 2])
    np.testing.assert_allclose(moved["velocity"][:, 2], [-10, np.nan, 10])
    empty = combine_kinematics(data, bin_num=np.full((3, 3), -1))
    assert (empty["weight"] == 0).all() and np.isnan(empty["velocity"]).all()


def test_empty_view_has_undefined_moments(stars):
    with pytest.warns(UserWarning, match="no particles"):
        data = ProjectedKinematics(grid())(stars[:0])
    assert np.isnan(data["velocity"]).all() and np.isnan(data["dispersion"]).all()
    assert np.isnan(data["apertures"]["lambda_r"]).all()
    assert (data["weight"] == 0).all()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"axis_ratio": 0},
        {"axis_ratio": 2},
        {"pa_deg": np.nan},
        {"weight_field": "  "},
        {"weight_field": "lum", "band": "V"},
        {"apertures": [1, 1]},
        {"apertures": [-2]},
        {"systemic_velocity": np.inf},
    ],
)
def test_invalid_configuration(stars, kwargs):
    with pytest.raises(ValueError):
        ProjectedKinematics(grid(), **kwargs)(stars)


def test_invalid_particle_data_and_grids(stars):
    with pytest.raises(ValueError, match="bins"):
        ProjectedKinematics(grid().transform(AlignVec([1, 0, 0])))
    stars["mass"][0] = -1
    with pytest.raises(ValueError, match="mass"):
        ProjectedKinematics(grid())(stars)
    stars["mass"][0] = 0
    stars["vz"][0] = np.inf
    with pytest.raises(ValueError, match="vz"):
        ProjectedKinematics(grid())(stars)


def test_invalid_spatial_mixing(stars):
    data = ProjectedKinematics(grid())(stars)
    for psf in ([[0]], [[1, 1]], [[-1, 2, 1]], [[np.nan]]):
        with pytest.raises(ValueError):
            combine_kinematics(data, psf=psf)
    for labels in (np.zeros((2, 3), dtype=int), np.ones((3, 3)), np.full((3, 3), -2)):
        with pytest.raises(ValueError):
            combine_kinematics(data, bin_num=labels)
    other = ProjectedKinematics(Bin1D("x", edges=[-2, 0, 4]) @ Bin1D("y", edges=[-2, 2]))(stars)
    with pytest.raises(ValueError, match="uniform"):
        combine_kinematics(other, psf=[[1]])


def test_gadget_indexed_stars_recover_direct_second_moment(subfind):
    view = subfind.star[np.arange(0, 1024, 2)]
    calc = ProjectedKinematics(Bin1D("x", nbins=7) @ Bin1D("z", nbins=3))
    data = calc(view)
    assert data["los_axis"] == "y" and data["count"].sum() == len(view)
    weight = np.asarray(data["weight"])
    measured = np.average(np.asarray(data["v_rms"])[weight > 0] ** 2, weights=weight[weight > 0])
    vy = np.asarray(view["vy"].in_units("km s^-1"), dtype=float)
    expected = np.average(vy**2, weights=np.asarray(view["mass"], dtype=float))
    assert measured == pytest.approx(expected, rel=1e-6)


def test_pooling_constant_velocity_pixels_cannot_introduce_a_gradient():
    x, y = np.indices((6, 6)) - 2.5
    sim = pynbody.new(star=x.size)
    sim["pos"] = SimArray(np.c_[x.ravel(), y.ravel(), np.zeros(x.size)], "kpc")
    sim["mass"] = SimArray(np.random.default_rng(91).lognormal(size=x.size), "Msol")
    sim["vel"] = SimArray(np.zeros((x.size, 3)), "km s^-1")
    sim["vz"][:] = 1e12
    xy = Bin1D("x", -3, 3, 6) @ Bin1D("y", -3, 3, 6)
    data = ProjectedKinematics(xy)(sim)
    # Start from the exact field so this also exercises detached pooling in isolation.
    data["velocity"][:] = 1e12
    labels = np.repeat(np.arange(9).reshape(3, 3), 2, axis=0).repeat(2, axis=1)
    mixed = combine_kinematics(data, bin_num=labels)
    np.testing.assert_array_equal(mixed["velocity"], 1e12)
    assert np.isnan(mixed["apertures"]["kinematic_pa_deg"]).all()
