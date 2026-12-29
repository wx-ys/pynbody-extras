"""Use one fit through detached images, graphs, a stored Study and a fresh process."""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray

from pynbodyext.calculate import (
    Bin1D,
    CalculatorBase,
    ImagePost,
    JointPhotometry,
    PhotometricDecomposition,
    Pipeline,
    PostprocessorBase,
    ValueCodec,
)
from pynbodyext.imaging.image import ImageData, gaussian_psf
from pynbodyext.imaging.photometry import PhotometricFit, fit, render


def particles():
    y, x = np.indices((15, 19)) - np.array([7, 9])[:, None, None]
    snap = pynbody.new(star=x.size)
    snap["pos"] = SimArray(np.c_[x.ravel(), y.ravel(), np.zeros(x.size)], "kpc")
    snap["vel"].units = "km s^-1"
    edges = (-9.5, 9.5, -7.5, 7.5)
    m = render(
        ImageData(np.zeros_like(x), extent=edges),
        {"disk": {"profile": "exponential", "h": 3, "q": 0.62, "pa": 17, "flux": 320}},
    )
    snap["mass"] = SimArray(m.data.ravel(), "Msol")
    snap["blue"] = SimArray(2 * m.data.ravel(), "Msol")
    grid = Bin1D("x", -9.5, 9.5, 19) @ Bin1D("y", -7.5, 7.5, 15)
    return snap, grid


def test_stellar_observation_area_and_labels_survive_image_post():
    from stellar_helpers import field, tracers

    from pynbodyext import properties as p, viz

    sim = tracers([0.98, 0.5, -0.4, 0.7, 0.1, -0.8], [0.3, 1.0, 1.5, 1.8, 2.1, 3.0])
    stars = p.StellarKinematics(field(), axis=(0, 0, 1))(sim)
    obs = viz.stellar_maps(
        stars,
        width=8,
        resolution=16,
        fields=("mass", "surface_density", "luminosity"),
        columns={"luminosity": SimArray(np.arange(1.0, 7.0), "erg s^-1")},
        sigma=0,
        components="total",
    )
    fixed = {"disk.x0": 0, "disk.y0": 0, "disk.q": 0.7, "disk.pa": 18, "disk.h": 1.5}
    measured = [
        obs.image("total." + key).post.decompose(model="disk", fixed=fixed)
        for key in ("mass", "surface_density", "luminosity")
    ]
    mass, density, light = measured
    assert all(r.success and r.n_pixels == 16**2 for r in measured)
    assert mass.kind == density.kind == "mass" and light.kind == "light"
    assert density.surface_brightness and not mass.surface_brightness
    assert mass.params["disk.flux"] == pytest.approx(density.params["disk.flux"])
    np.testing.assert_allclose(mass.model.data, density.model.data * 0.25)
    assert mass.fingerprint != density.fingerprint


def test_image_post_replay_and_settings_identity():
    snap, grid = particles()
    plan = grid["mass.sum"].image
    source = plan(snap)
    assert ImagePost.available()["decompose"] is PhotometricDecomposition
    keep = np.ones(source.shape, dtype=bool)
    keep[2, 5] = False
    psf = gaussian_psf(fwhm=1.25)
    kwargs = {"kind": "mass", "mask": keep, "psf": psf, "variance": SimArray(1.0, "Msol^2")}
    op = PhotometricDecomposition("disk", **kwargs)
    bound = plan.decompose("disk", **kwargs)
    assert isinstance(bound, PostprocessorBase)
    assert bound.signature_key == op(plan).signature_key
    assert bound.operation == "image.decompose"
    assert bound.signature_key != plan.decompose("disk", starts=2, **kwargs).signature_key
    assert (
        bound.signature_key
        != plan.decompose("disk", **{**kwargs, "psf": psf[::-1] * np.arange(1, len(psf) + 1)}).signature_key
    )
    expected = fit(source, "disk", **kwargs)
    eager = source.post.decompose(model="disk", **kwargs)
    keep[:] = False
    psf[:] = 0
    replay = CalculatorBase.from_key(bound.signature_key)
    assert replay.signature_key == bound.signature_key
    for fit1 in [eager, op.apply(source), bound(snap), replay(snap)]:
        assert fit1.success and fit1.params == pytest.approx(expected.params)
        assert np.array_equal(fit1.band.valid, expected.band.valid)
        assert fit1.band.flux_unit == "Msol" and fit1.coordinate_unit == "kpc"
        np.testing.assert_allclose(fit1.model.data, expected.model.data)


def test_fine_response_recipe_identity_and_replay():
    snap, grid = particles()
    source = grid["mass.sum"].image
    kernel = gaussian_psf(sigma=1.5)
    fixed = {"point.x0": 0.1, "point.y0": 0.2}
    op = source.decompose("point", fixed=fixed, psf=kernel, psf_oversample=2)
    assert op.signature_key != source.decompose("point", fixed=fixed, psf=kernel).signature_key
    assert CalculatorBase.from_key(op.signature_key)(snap).band.psf_oversample == 2
    factors = {"g": 2, "i": 1}
    joint = JointPhotometry("point", fixed=fixed, psf=kernel, psf_oversample=factors)
    job = joint(Pipeline({"i": source, "g": grid["blue.sum"].image}))
    factors["g"] = 3
    restored = CalculatorBase.from_key(job.signature_key)(snap)
    codec = ValueCodec(portable_only=True)
    result = codec.decode(codec.encode(restored))
    assert result.bands["g"].psf_oversample == 2 and result.bands["i"].psf_oversample == 1
    for band in result.bands:
        np.testing.assert_allclose(result.render(band).data, result.bands[band].model.data, atol=1e-11)


def test_named_pipeline_and_portable_result(tmp_path):
    snap, grid = particles()
    pipeline = Pipeline({"i": grid["mass.sum"].image, "g": grid["blue.sum"].image})
    job = JointPhotometry("disk", variance={"g": 0.1, "i": 0.25})(pipeline)
    direct = job(snap)
    assert isinstance(direct, PhotometricFit) and direct.success
    assert direct.params["disk.flux@g"] == pytest.approx(640)
    assert direct.params["disk.flux@i"] == pytest.approx(320)
    assert CalculatorBase.from_key(job.signature_key)(snap).params == pytest.approx(direct.params)
    codec = ValueCodec(portable_only=True)
    saved = tmp_path / "fit.json"
    saved.write_text(json.dumps(codec.encode(direct), allow_nan=False), encoding="utf8")
    restored = codec.decode(json.loads(saved.read_text(encoding="utf8")))
    assert isinstance(restored, PhotometricFit)
    assert restored.params == direct.params and restored.names == direct.names
    np.testing.assert_allclose(restored.covariance, direct.covariance)
    np.testing.assert_allclose(restored.bands["g"].components["disk"].data, direct.bands["g"].components["disk"].data)
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import json,sys,pathlib
from pynbodyext.calculate import ValueCodec
r=ValueCodec(portable_only=True).decode(json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf8")))
assert type(r).__name__ == "PhotometricFit" and r.success
assert r.bands["i"].model.shape == (15,19)
assert "matplotlib.pyplot" not in sys.modules
""",
            str(saved),
        ],
        check=True,
    )


def test_typed_fields_and_registered_masks_survive_binding():
    snap, grid = particles()
    mass = grid["mass.sum"](snap)
    keep = mass > 0.4
    expected = fit(mass.image, "disk", mask=keep)
    job = grid["mass.sum"].image.decompose("disk", mask=keep)
    r = CalculatorBase.from_key(job.signature_key)(snap)
    np.testing.assert_array_equal(r.band.valid, np.asarray(keep).T)
    assert r.params == pytest.approx(expected.params)
    bad = ImageData(np.ones(mass.image.shape), extent=(1, 20, 1, 16), x_units="kpc", y_units="kpc")
    with pytest.raises(ValueError, match="edges"):
        PhotometricDecomposition("disk", mask=bad).apply(mass.image)


def test_isophote_initialization_on_reversed_and_scaled_axes():
    from native_helpers import require_native

    require_native()
    im = ImageData(np.zeros((61, 71)), extent=(35.5, -35.5, -30500.0, 30500.0), x_units="kpc", y_units="pc")
    source = {"disk": {"profile": "exponential", "h": 6, "pa": 29, "q": 0.68, "flux": 350.0}}
    data = render(im, source)
    ring = data.fit_isophotes([8.0, 11.0, 14.0], sma0=11.0, pa=0.2, threads=1).get_closest(11.0, valid_only=True)
    params = {"x0": ring.x0, "y0": ring.y0, "q": 1.0 - ring.eps, "pa": float(np.degrees(ring.pa))}
    assert abs(params["pa"] - 29.0) < 0.2 and abs(params["q"] - 0.68) < 0.003
    result = fit(data, {"disk": dict(profile="exponential", **params)})
    assert result.success and result.params["disk.pa"] == pytest.approx(29.0)
    assert result.params["disk.q"] == pytest.approx(0.68)


def test_bound_labelled_centre_limits_and_softening_use_image_units():
    snap, grid = particles()
    plan = grid["mass.sum"].image
    h = SimArray(3000.0, "pc")
    model = {"disk": {"profile": "exponential", "x0": SimArray(0.0, "pc"), "h": h, "q": 0.62, "pa": "17 deg"}}
    options = {
        "fixed": {"disk.h": h},
        "bounds": {"disk.pa": ("5 deg", "45 deg")},
        "objective": "asinh",
        "softening": SimArray(3.0, "0.1 Msol"),
    }
    bound = plan.decompose(model, **options)
    key = bound.signature_key
    h[...] = 1000.0
    replay = CalculatorBase.from_key(key)
    assert replay.signature_key == key
    for result in (bound(snap), replay(snap)):
        assert result.success and result.band.softening == pytest.approx(0.3)
        assert result.fixed["disk.h"] == pytest.approx(3.0)
        assert result.bounds["disk.pa"] == pytest.approx((5, 45))
        assert result.params["disk.flux"] == pytest.approx(320)


def test_static_config_cannot_drift_after_construction():
    image = render(ImageData(np.zeros((7, 7))), {"p": {"profile": "point", "flux": 5}})
    model = {"p": {"profile": "point"}}
    fixed = {"p.x0": 3.5, "p.y0": 3.5}
    post = PhotometricDecomposition(model, fixed=fixed)
    model["p"]["profile"] = "disk"
    fixed["p.x0"] = 6.0
    assert post.apply(image).params["p.flux"] == pytest.approx(5)
    with pytest.raises(TypeError, match="named"):
        PhotometricDecomposition("point", objective=lambda model, data: model - data)


def test_study_export_reuses_pinned_fit(tmp_path):
    pytest.importorskip("sqlalchemy")
    from test_database import write_snapshot

    import pynbodyext as pe

    path = tmp_path / "db"
    snap = write_snapshot(tmp_path / "snap")
    grid = Bin1D("x", -0.5, 10.5, 11) @ Bin1D("y", -0.5, 11.5, 12)
    calc = grid["mass.sum"].image.decompose("point", kind="mass", fixed={"point.x0": 3.0, "point.y0": 4.0})
    with pe.Database(path) as db:
        objects = [db.register(snap, simulation="stars", snapshot=str(i)) for i in (2, 3)]
        study = db.study(objects=objects, calculations={"structure": calc})
        table = study.run()
        assert all(step.action == "reuse" for step in study.plan())
        assert table.cell(objects[0], "structure").value.params["point.flux"] == pytest.approx(2.0)
        export = tmp_path / "measurements"
        table.save(export)
        refs = tuple(table.cell(obj, "structure").ref.record_ref for obj in objects)
    offline = pe.StudyTable.load(export)
    assert len(offline.objects) == 2
    for i, obj in enumerate(offline.objects):
        cell = offline.cell(obj, "structure")
        assert cell.ref.record_ref == refs[i]
        assert cell.value.kind == "mass" and cell.value.model.shape == (12, 11)
        assert cell.value.summary()["point.flux"] == pytest.approx(2.0)
