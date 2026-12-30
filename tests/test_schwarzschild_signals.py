"""Compare linear orbit integrals to direct particle and detector measurements."""

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray

from pynbodyext.analysis.schwarzschild import OrbitContributions, OrbitMaps, build_library, orbit_starts, raw_moments
from pynbodyext.calculate import Bin1D
from pynbodyext.properties import ProjectedKinematics, combine_kinematics
from pynbodyext.util.camera import Camera


def free(q):
    return np.full(len(q), -1e6), np.zeros_like(q)


def launches():
    q = [[-1, 0, 0], [0, 0, 0], [1, 0, 0], [0, 0, 0], [2, 0, 0]]
    v = [[0, 0, 10], [0, 0, -20], [0, 0, 30], [0, 0, 20], [0, 0, 70]]
    return orbit_starts(q, v, tags={"age": [2, 3, 4, 7, 8], "metallicity": np.arange(5) / 100})


def camera():
    return Camera([0, 0, 0], [0, 0, 1], (3, 1), 1, (3, 1))


def library():
    return build_library(free, launches(), dt=0.1, steps=12, batch_size=2)


def test_psf_crop_and_full_histogram_including_velocity_tails(tmp_path):
    lib = library()
    # An asymmetric instrumental response detects a mistaken transpose or correlation.
    block = lib.project(camera(), psf=[[0, 3, 1]], velocity_edges=[-20, 0, 20], path=tmp_path / "sky.h5")
    np.testing.assert_allclose(block.outside, [0, 0, 0, 0, 1], atol=1e-14)
    np.testing.assert_allclose(block.psf_loss, [0, 0, 0.25, 0, 0], atol=1e-14)
    np.testing.assert_allclose(block.coverage, [1, 1, 0.75, 1, 0])
    np.testing.assert_allclose(block.velocity_loss, [0, 0, 0.75, 0, 0], atol=1e-14)
    expected = np.array([[0.75, 0, 0, 0, 0], [0.25, 0.75, 0, 0.75, 0], [0, 0.25, 0.75, 0.25, 0]])
    np.testing.assert_allclose(block.matrix("F").toarray(), expected)
    w = np.array([3, 2, 1, 4, 5.0])
    model = block.predict(w)
    np.testing.assert_allclose(model.F, (expected @ w)[None])
    np.testing.assert_allclose(model.Fv, (expected @ (w * [10, -20, 30, 20, 70]))[None])
    np.testing.assert_allclose(model.Fv2, (expected @ (w * [100, 400, 900, 400, 4900]))[None])
    np.testing.assert_allclose(model.losvd[0, :, 0], expected[:, 1] * 2)
    np.testing.assert_allclose(model.losvd[0, :, 1], expected[:, 0] * 3 + expected[:, 3] * 4)
    assert model.budget["total"] == 15
    assert model.budget["outside"] == pytest.approx(5.0)
    assert model.budget["velocity_loss"] == pytest.approx(0.75)
    assert model.budget["psf_loss"] == pytest.approx(0.25)
    np.testing.assert_allclose(model.age, ((expected @ (w * [2, 3, 4, 7, 8])) / (expected @ w))[None])
    np.testing.assert_allclose(model.metallicity, ((expected @ (w * np.arange(5) / 100)) / (expected @ w))[None])
    for lazy in True, False:
        loaded = OrbitContributions.load(tmp_path / "sky.h5", lazy=lazy)
        assert loaded.signature == block.signature
        for key in block.fields:
            a = block.matrix(key)
            op = loaded.matrix(key, stream=True)
            np.testing.assert_allclose(op @ w, a @ w)
            y = np.arange(a.shape[0], dtype=float)
            np.testing.assert_allclose(op.T @ y, a.T @ y)
            np.testing.assert_allclose(loaded.predict(w)[key], model[key])
    out = tmp_path / "map.h5"
    model.save(out)
    restored = OrbitMaps.load(out)
    np.testing.assert_allclose(restored.observation().image("velocity").data, model.velocity)
    assert restored.losvd.units == model.F.units


def test_intrinsic_bin_grid_units_moments_and_full_mass():
    starts = orbit_starts(SimArray([[0, 0, 0], [1000, 0, 0], [-500, 0, 0]], "pc"), [[1, 2, 3], [-1, 4, 5], [1, 2, 3]])
    lib = build_library(free, starts, dt=0.01, steps=10)
    grid = Bin1D("x", edges=SimArray([-1000, 0, 1000], "pc")) @ Bin1D("y", edges=[-1, 1]) @ Bin1D("z", edges=[-2, 2])
    block = lib.intrinsic(grid)
    w = np.array([1, 2, 4.0])
    pred = block.predict(w)
    np.testing.assert_allclose(pred.F[:, 0, 0], [4, 3])
    np.testing.assert_allclose(pred.density[:, 0, 0], [4 / 8, 3 / 8])
    np.testing.assert_allclose(pred.velocity_y[:, 0, 0], [2, 10 / 3])
    np.testing.assert_allclose(pred.dispersion_z[1], np.sqrt(8) / 3)
    np.testing.assert_allclose(pred.covariance_xy[1], -8 / 9)
    np.testing.assert_allclose(block.matrix("density") @ w, pred.density.ravel())
    assert pred.density.units.ratio("Msol kpc^-3") == 1
    assert pred.Fvxvy.units.ratio("Msol km^2 s^-2") == 1
    np.testing.assert_allclose(block.coverage, 1)
    assert block.total(7).hard
    assert not block.total(7, error=0.5).hard
    with pytest.raises(ValueError, match="available linear"):
        block.matrix("velocity_y")
    with pytest.raises(ValueError, match="projected"):
        pred.observation()


def test_masked_constraints_reuse_camera_and_reject_incompatible_data():
    lib = library()
    block = lib.project(camera())
    w = np.array([1.0, 2.0, 3.0, 2.0, 5.0])
    target = block.predict(w)
    assert target.velocity[0, 1] == 0
    assert target.dispersion[0, 1] == pytest.approx(20)
    np.testing.assert_allclose(target.v_rms, [[10, 20, 30]])
    assert np.isnan(target.v_over_sigma[0, 0])
    mask = np.array([[True, False, True]])
    for stream in True, False:
        data = target.F.copy()
        data[~mask] = np.nan
        con = block.constraint("F", data.in_units("kg"), error=SimArray(1.0, "Msol"), mask=mask, stream=stream)
        np.testing.assert_allclose(con.matrix @ w, con.target)
        np.testing.assert_allclose(con.matrix.T @ con.target, [1, 0, 3, 0, 0])
        assert con.unit == "Msol"
    for bad in ("dispersion", "h3", "v_over_sigma"):
        with pytest.raises(ValueError, match="linear"):
            block.constraint(bad, target.F)
    other = lib.project(Camera([0, 0, 0], [1, 0, 0], (3, 1), 1, (3, 1)))
    with pytest.raises(ValueError, match="geometry"):
        other.constraint("F", target)
    with pytest.raises(ValueError):
        block.constraint("F", target, error=0.0)
    assert other.signature != block.signature


def test_mass_and_light_kinematics_and_independent_particle_targets():
    lib = library()
    ml = np.array([1, 1, 2, 3, 4.0])
    light = lib.project(camera(), mass_to_light=ml, light_unit="W")
    w = np.ones(5)
    pred = light.predict(w)
    np.testing.assert_allclose(pred.F, [[1, 4 / 3, 0.5]])
    assert pred.F.units.ratio("W") == 1
    assert pred.brightness.units.ratio("W kpc^-2") == 1
    assert pred.velocity[0, 1] == pytest.approx(-10.0)
    assert pred.dispersion[0, 1] == pytest.approx(np.sqrt(300))
    assert pred.age[0, 1] == pytest.approx(4)
    assert pred.budget["total"] == pytest.approx((w / ml).sum())
    np.testing.assert_allclose(light.total(pred.budget["total"]).matrix @ w, [(w / ml).sum()])
    sample = lib.replay(w)
    direct = light.observe(
        sample.position,
        sample.velocity,
        SimArray(np.asarray(sample.mass) / ml[sample.orbit_index], "W"),
        tags=sample.tags,
    )
    for key in light.fields:
        np.testing.assert_allclose(pred[key], direct[key], atol=1e-11)
    snap = sample.snapshot()
    with pytest.raises(ValueError, match="independent luminosities"):
        light.observe(snap)
    mass = lib.project(camera())
    direct_mass = mass.observe(snap)
    np.testing.assert_allclose(direct_mass.F, mass.predict(w).F)
    np.testing.assert_allclose(direct_mass.velocity, mass.predict(w).velocity, atol=1e-13)
    with pytest.raises(ValueError):
        lib.project(camera(), mass_to_light=[1, 1, 2, 0, 4])
    assert mass.signature != light.signature
    same = lib.project(camera(), mass_to_light=SimArray(2.0, "Msol W^-1"), light_unit="W")
    np.testing.assert_allclose(same.observe(snap).F, 0.5 * np.asarray(direct_mass.F))


def test_projected_kinematics_same_psf_and_apertures():
    lib = library()
    w = np.array([1, 2, 3, 4, 5.0])
    psf = np.array([[0, 1, 0], [1, 3, 1], [0, 0, 0]])
    view = Camera([0, 0, 0], [0, 0, 1], (3, 2), 1, (3, 2))
    block = lib.project(view, psf=psf)
    pred = block.predict(w)
    stars = lib.replay(w).snapshot()
    bins = Bin1D("x", edges=[-1.5, -0.5, 0.5, 1.5]) @ Bin1D("y", edges=[-1, 0, 1])
    measured = ProjectedKinematics(bins, apertures=[1, 2])(stars)
    reference = combine_kinematics(measured, psf=psf)
    data = pred.kinematics([1, 2])
    for key in "weight", "velocity", "dispersion", "v_rms":
        np.testing.assert_allclose(data[key], reference[key], atol=1e-6, equal_nan=True)
    for key in "v_over_sigma", "lambda_r":
        np.testing.assert_allclose(data["apertures"][key], reference["apertures"][key], atol=1e-12, equal_nan=True)


def test_propagated_correlated_moments_against_numerical_jacobian():
    x = np.array([2.0, 3.0, -4.0, 6.0, 7.0, 2.0])
    a = np.random.default_rng(89).normal(size=(6, 6))
    covariance = a @ a.T
    target, out = raw_moments(*np.split(x, 3), covariance, convention="moments")

    def transform(y):
        f, v, s = np.split(y, 3)
        return np.r_[f, f * v, f * (v**2 + s**2)]

    h = np.eye(6) * 1e-5
    jac = np.column_stack([(transform(x + dx) - transform(x - dx)) / 2e-5 for dx in h])
    np.testing.assert_allclose(target, transform(x))
    np.testing.assert_allclose(out, jac @ covariance @ jac.T, rtol=2e-9)
    with pytest.raises(ValueError, match="Gaussian"):
        raw_moments(*np.split(x, 3), covariance, convention="gaussian_fit")
    with pytest.raises(ValueError, match="positive definite"):
        raw_moments(*np.split(x, 3), np.ones((6, 6)), convention="moments")
    mask = np.array([[True, False, True]])
    joint = (
        library().project(camera()).kinematic_constraint(*np.split(x, 3), covariance, mask=mask, convention="moments")
    )
    np.testing.assert_allclose(joint.target, target)
    np.testing.assert_allclose(joint.covariance, out)
    assert joint.matrix.shape == (6, 5)
