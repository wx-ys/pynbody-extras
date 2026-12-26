"""Velocity maps share a single numerical operation on images, plans and detached data."""

import numpy as np
import pynbody
import pytest
from native_helpers import require_native
from pynbody.array import SimArray

from pynbodyext.calculate import Bin1D, CalculatorBase, ImagePost, calculator_from_signature
from pynbodyext.calculate.store.codec import ValueCodec
from pynbodyext.imaging.image import ImageData
from pynbodyext.properties import ProjectedKinematics


def stars():
    y, x = np.indices((51, 73)) - np.array([25, 36])[:, None, None]
    snap = pynbody.new(star=x.size)
    snap["pos"] = SimArray(np.c_[x.ravel(), y.ravel(), np.zeros(x.size)], "kpc")
    snap["vel"].units = "km s^-1"
    snap["vz"] = (65 * x / np.sqrt(9 + x**2 + 2.25 * y**2)).ravel()
    snap["mass"] = SimArray(np.ones(x.size), "Msol")
    snap["mass"][25 * 73 + 53] = 0
    sky = Bin1D("x", -36.5, 36.5, 73) @ Bin1D("y", -25.5, 25.5, 51)
    return snap, sky


def test_kinemetry_binds_to_velocity_fields_and_projected_kinematics_once():
    require_native()
    from pynbodyext.calculate import Kinemetry
    from pynbodyext.imaging.image import KinemetryProfile, KinemetryRing
    from pynbodyext.plot import image as plotting

    assert plotting.KinemetryProfile is KinemetryProfile and plotting.KinemetryRing is KinemetryRing
    assert ImagePost.available()["kinemetry"] is Kinemetry
    snap, sky = stars()
    settings = {"sma": [9, 13, 17, 21], "q": 2 / 3}
    field = sky["los_velocity"]
    raw = field(snap).image
    op = Kinemetry(**settings)
    expected = op.apply(raw)
    assert isinstance(expected, KinemetryProfile)
    assert expected.valid.all() and expected.coverage[2] < 1
    assert isinstance(expected[0], KinemetryRing)
    assert expected[0].k1.in_units("m s^-1") > 60000
    assert expected[expected.valid][-1].sma.in_units("pc") == pytest.approx(21000)
    assert isinstance(expected[1:], KinemetryProfile)
    plan = field.image.kinemetry(**settings)
    assert plan.operation == "image.kinemetry"
    assert op(field.image).signature_key == plan.signature_key
    projected = ProjectedKinematics(sky).image().kinemetry(**settings)
    assert projected.operation == "image.kinemetry"
    assert field.image.kinemetry([9, 13, 17, 21], q=0.72).signature_key != plan.signature_key
    codec = ValueCodec(portable_only=True)
    stored = codec.decode(codec.encode(expected))
    ring = codec.decode(codec.encode(expected[2]))
    assert isinstance(ring, KinemetryRing)
    np.testing.assert_array_equal(ring.coordinates(), expected[2].coordinates())
    mixed = sky.kinematics(psf=[[1]])(snap)
    for actual in (
        raw.kinemetry(**settings),
        raw.post.kinemetry(**settings),
        mixed.image().kinemetry(**settings),
        CalculatorBase.from_key(plan.signature_key)(snap),
        CalculatorBase.from_key(projected.signature_key)(snap),
        stored,
    ):
        assert isinstance(actual, KinemetryProfile)
        assert actual.sma.units == expected.sma.units and actual.k1.units == expected.k1.units
        for name in expected.keys():
            np.testing.assert_allclose(actual[name], expected[name], atol=1e-10)
    np.testing.assert_allclose(mixed.image("dispersion").data, mixed.dispersion.T)
    assert isinstance(ProjectedKinematics(sky).image("dispersion")(snap), ImageData)
    with pytest.raises(TypeError, match="ImageData"):
        op.apply(mixed)


def test_signature_freezes_mask_errors_radii_and_axis_ratio_limits():
    require_native()
    from pynbodyext.calculate import Kinemetry

    snap, sky = stars()
    field = sky["los_velocity"]
    mask = sky(snap)["mass.sum"] > 0
    radii = np.array([8.0, 13.0, 18.0])
    error = np.full((51, 73), 2.0)
    limits = [0.5, 0.95]
    bins = np.arange(error.size, dtype=np.int64).reshape(error.shape) // 3
    op = Kinemetry(radii, q_bounds=limits, mask=mask, error=error, error_bins=bins)
    signature = op(field.image).to_signature(inline_array_bytes=error.nbytes)
    reference = field(snap).image.kinemetry(radii, q_bounds=limits, mask=np.array(mask).T, error=error, error_bins=bins)
    radii[:] = 0
    error[:] = 0
    bins[:] = -1
    limits[:] = [0.1, 0.2]
    assert op.sma == (8, 13, 18) and op.q_bounds == (0.5, 0.95)
    assert not op.mask.flags.writeable and not op.error.flags.writeable and not op.error_bins.flags.writeable
    actual = calculator_from_signature(signature)(snap)
    assert actual.valid.all() and np.isfinite(actual.k1_err).all()
    for name in reference.keys():
        np.testing.assert_array_equal(actual[name], reference[name])


def test_kinemetry_can_be_bound_without_native_solver(monkeypatch):
    from pynbodyext.util import deps

    monkeypatch.setattr(deps, "_native_symbol", lambda name: None)
    _, sky = stars()
    plan = sky["los_velocity"].image.kinemetry([5, 7])
    assert CalculatorBase.from_key(plan.signature_key).signature_key == plan.signature_key
    with pytest.raises(ValueError, match="sma"):
        sky["los_velocity"].image.kinemetry(np.ma.array([3, 4], mask=[True, False]))


def test_post_snapshots_scalar_arrays_before_binding_and_validates_settings():
    from pynbodyext.calculate import Kinemetry

    _, sky = stars()
    image = sky["los_velocity"].image
    q = np.array(0.65)
    x0 = np.array(0.0)
    op = Kinemetry(5, q=q, x0=x0, n_samples=np.int64(32))
    q[()] = 0.25
    x0[()] = 7.0
    assert op(image).signature_key == Kinemetry([5], q=0.65, x0=0.0, n_samples=32)(image).signature_key
    for name, value in [
        ("q", 2),
        ("x0", np.inf),
        ("y0", True),
        ("pa_deg", SimArray(1, "rad")),
        ("min_coverage", 0),
        ("min_k1", -1),
        ("n_samples", 33),
    ]:
        with pytest.raises(ValueError, match=name):
            Kinemetry(**{name: value})


def test_reversed_ifu_survives_storage_and_consistent_velocity_errors():
    require_native()
    from pynbodyext.calculate import Kinemetry

    y, x = np.indices((81, 81)) - 40
    im = ImageData(
        150 * x / np.sqrt(x**2 + 4 + 2 * y**2),
        extent=(20, -20, -20, 20),
        units="km/s",
        x_units="arcsec",
        y_units="arcsec",
    )
    error = 1 + 0.02 * x + 0.01 * np.abs(y)
    op = Kinemetry(SimArray([0.1, 0.2], "arcmin"), error=SimArray(error * 1000, "m s^-1"))
    codec = ValueCodec(portable_only=True)
    stored = codec.decode(codec.encode(im))
    fit = op.apply(stored)
    assert fit.valid.all()
    np.testing.assert_allclose(fit.sma.in_units("arcsec"), [6, 12])
    np.testing.assert_allclose(fit.pa_deg, 180, atol=0.1)
    np.testing.assert_allclose(fit.k1_err, im.kinemetry([6, 12], error=error).k1_err)
    # A reference just below 180 degrees and one just above zero have
    # opposite signed coefficients. In both cases +x is approaching.
    ring = fit[0]
    speed = ring.model([0.0, np.pi]).in_units("m s^-1")
    direction = np.sign(np.cos(np.deg2rad(ring.axis_pa_deg)))
    np.testing.assert_allclose(speed, direction * np.array([-1, 1]) * fit.k1[0] * 1000, rtol=0.003)
