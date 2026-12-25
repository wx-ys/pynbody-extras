"""Scalar kinematic maps share one particle measurement and one pure map analysis."""

from typing import get_type_hints

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray

from pynbodyext.calculate import Bin1D, CalculatorBase, Field2D, Pipeline
from pynbodyext.extensions.posts.kinematics import KinematicsPost
from pynbodyext.calculate.bins.kinematics import KinematicsResult
from pynbodyext.calculate.store.base import ValueCodec
from pynbodyext.properties import ProjectedKinematics, combine_kinematics
from pynbodyext.transforms import AlignVec


def plane(a="x", b="y"):
    return Bin1D(a, edges=[-1.5, -0.5, 0.5, 1.5]) @ Bin1D(b, edges=[-1.0, 0.0, 1.0])


@pytest.fixture
def disc():
    s = pynbody.new(star=8)
    s["pos"] = SimArray(
        [[-1, 0.5, 0], [-1, 0.5, 0], [1, 0.5, 0], [1, 0.5, 0], [0, -0.5, 0], [0, -0.5, 0], [1, -0.5, 0], [2, -0.5, 0]],
        "kpc",
    )
    s["vel"].units = "km s^-1"
    s["vz"][:] = [-12, -8, 8, 12, 1, -1, 5, 99]
    s["mass"] = SimArray([1, 1, 1, 1, 2, 1, 1, 100], "Msol")
    s["light"] = SimArray([1, 3, 2, 1, 2, 0, 0, 100], "erg s^-1")
    s["V_mag"] = SimArray([0, 2.5, 1, 1, 2, 1, 1, 0])
    return s


def same_maps(measured, expected):
    assert isinstance(measured, KinematicsResult)
    assert set(measured) == set(expected)
    for key, value in expected.items():
        if key == "apertures":
            for stat, array in value.items():
                np.testing.assert_allclose(measured.apertures[stat], array, atol=1e-10)
        elif isinstance(value, np.ndarray):
            actual = measured[key]
            if isinstance(value, SimArray):
                actual = actual.in_units(value.units)
            np.testing.assert_allclose(actual, value, atol=1e-10)
        else:
            assert measured[key] == value


@pytest.mark.parametrize("params", [{}, {"weight_field": "light"}, {"band": "V", "systemic_velocity": "5000 m s^-1"}])
def test_projected_columns_plan_live_archive_and_pure_post(disc, params):
    xy = plane()
    profile = {"apertures": [0.25, "1 kpc", "2000 pc"], "axis_ratio": 0.7, "pa_deg": 30}
    expected = ProjectedKinematics(xy, **params, **profile)(disc)
    plan = xy.kinematics(**params, **profile)
    assert xy.active == ()
    assert CalculatorBase.from_key(plan.signature_key).signature_key == plan.signature_key
    codec = ValueCodec(portable_only=True)
    same_maps(codec.decode(codec.encode(CalculatorBase.from_key(plan.signature_key)(disc))), expected)
    grid = xy(disc)
    same_maps(grid.kinematics(**params, **profile), expected)
    q = xy.queries.kinematics(**params)
    assert q == grid.queries.kinematics(**params)
    for name in ("weight", "velocity", "dispersion", "count", "v_rms"):
        field = grid[getattr(q, name)]
        assert isinstance(field, Field2D)
        np.testing.assert_allclose(field, expected[name])
        np.testing.assert_allclose(field.image.data, expected[name].T)
    saved = codec.decode(codec.encode(grid))
    same_maps(saved.kinematics(**params, **profile), expected)
    op = KinematicsPost(**params, **profile)
    same_maps(op.apply(saved), expected)
    with pytest.raises(TypeError, match="select"):
        op.apply(grid)
    with pytest.raises(KeyError, match="saved"):
        grid.select(q.velocity).kinematics(**params)


def test_one_pass_per_configuration_and_independent_psf(disc, monkeypatch):
    from pynbodyext.calculate.bins._measurements import _kinematics

    original = _kinematics.measure
    calls = []

    def counting(*args, **kwargs):
        calls.append(args)
        return original(*args, **kwargs)

    monkeypatch.setattr(_kinematics, "measure", counting)
    live = plane()(disc)
    np.testing.assert_allclose(live["los_velocity"][:, 1], [-10, np.nan, 10])
    np.testing.assert_allclose(live["los_dispersion"][:, 1], [2, np.nan, 2])
    blurred = live.kinematics(psf=[[1, 0, 1]])
    assert blurred.weight[1, 1] == pytest.approx(2)
    assert blurred.velocity[1, 1] == pytest.approx(0)
    assert blurred.dispersion[1, 1] == pytest.approx(np.sqrt(104))
    assert np.isnan(live.kinematics().velocity[1, 1])
    assert len(calls) == 1
    assert live.kinematics(weight_field="light").velocity[0, 1] == pytest.approx(-9)
    assert len(calls) == 2


def test_joint_mixing_uses_image_order_and_stable_dispersion(disc):
    xy = plane()
    disc["vz"][:] += 1e12
    labels = np.array([[-1, -1, -1], [5, 5, 5]])
    psf = [[1, 0, 1]]
    raw = ProjectedKinematics(xy)(disc)
    expected = combine_kinematics(raw, psf=psf, bin_num=labels)
    plan = xy.kinematics(psf=psf, bin_num=labels)
    labels[:] = 0
    psf[0][0] = 0
    result = CalculatorBase.from_key(plan.signature_key)(disc)
    same_maps(result, expected)
    assert result.dispersion[1, 1] == pytest.approx(np.sqrt(104))
    assert result.weight[:, 0].sum() == 0
    assert result.apertures["covered_area"][0] == 1


def test_explicit_operation_selects_static_settings_and_orients_typed_labels(disc):
    xy = plane()
    labels = xy(disc)["count"]
    settings = {"apertures": SimArray([500, 1200], "pc"), "systemic_velocity": SimArray(5000, "m s^-1")}
    op = KinematicsPost(**settings, bin_num=labels)
    assert get_type_hints(op.process)["return"] is KinematicsResult
    queries = xy.queries.kinematics()
    assert get_type_hints(xy.queries.kinematics)["return"] is type(queries)
    assert get_type_hints(type(queries))["velocity"] == get_type_hints(type(queries))["weight"]
    assert ("x", "y") in xy.queries.describe(queries.velocity)["coordinates"]
    assert not plane("r", "x").queries.describe(queries.velocity)["available"]
    selected = xy.select(*op.requires)
    plan = op(selected)
    shortcut = xy.kinematics(apertures=[0.5, 1.2], systemic_velocity=5, bin_num=np.asarray(labels).T)
    assert plan.signature_key == shortcut.signature_key
    raw = ProjectedKinematics(xy, apertures=[0.5, 1.2], systemic_velocity=5)(disc)
    expected = combine_kinematics(raw, bin_num=np.asarray(labels).T)
    same_maps(CalculatorBase.from_key(plan.signature_key)(disc), expected)
    same_maps(op.apply(selected(disc)), expected)
    q = xy.queries.kinematics(systemic_velocity=5)
    projected = CalculatorBase.from_key(xy[q.velocity].signature_key)(disc)
    np.testing.assert_allclose(projected.image.data, raw["velocity"].T)


def test_transformed_plan_and_changed_physical_units(disc):
    disc.properties.update(a=0.5, h=0.25)
    disc["pos"].units = "kpc a h^-1"
    xy = plane()
    transform = AlignVec(np.array([1.0, 0.0, 0.0]))
    old = ProjectedKinematics(xy).transform(transform)
    plan = xy.transform(transform).kinematics()
    output = Pipeline({"projected": plan, "native": xy.kinematics()})(disc)
    same_maps(output["projected"], old(disc))
    np.testing.assert_allclose(output["native"].velocity[:, 1], [-10, np.nan, 10])
    np.testing.assert_allclose(output["native"].pixel_area, 4)


def test_geometry_and_configuration_constraints(disc):
    with pytest.raises(ValueError, match="Cartesian"):
        plane("r", "x").kinematics()(disc)
    xy = plane()
    for settings in ({"axis_ratio": 0}, {"band": "V", "weight_field": "light"}, {"apertures": [2, 1]}):
        with pytest.raises(ValueError):
            xy.kinematics(**settings)(disc)
    with pytest.raises(ValueError, match="integer"):
        xy.kinematics(bin_num=np.ones((2, 3)))(disc)
    with pytest.raises(ValueError, match="uniform"):
        (Bin1D("x", edges=[-2, 0, 4]) @ Bin1D("y", edges=[-2, 2])).kinematics(psf=[[1]])(disc)


def test_xz_plane_second_moment(subfind):
    stars = subfind.star[np.arange(0, 1024, 2)]
    xz = Bin1D("x", nbins=7) @ Bin1D("z", nbins=3)
    result = xz.kinematics()(stars)
    assert result.los_axis == "y"
    mask = result.weight > 0
    observed = np.average(np.asarray(result.v_rms)[mask] ** 2, weights=np.asarray(result.weight)[mask])
    expected = np.average(
        np.asarray(stars["vy"].in_units("km s^-1"), dtype=float) ** 2, weights=np.asarray(stars["mass"])
    )
    assert observed == pytest.approx(expected, rel=1e-6)
