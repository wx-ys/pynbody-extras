"""Replay scientific projections and linear rendering as one observation."""

import json

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray

from pynbodyext.calculate import Bin1D, CalculatorBase, ImagePlan, InMemoryResultStore, VolumeData, VoronoiData
from pynbodyext.calculate.bins.observations import Observation, ObservationPlan, RenderPlan, View, view
from pynbodyext.calculate.store.codec import ValueCodec
from pynbodyext.imaging.volume import Camera, TransferFunction
from pynbodyext.properties import VoronoiMeasurement


@pytest.fixture
def gas():
    sim = pynbody.new(gas=12)
    xyz = np.indices((3, 2, 2)).reshape(3, -1).T
    sim["pos"] = SimArray(xyz + 0.5, "kpc")
    sim["mass"] = SimArray(1.0 + xyz @ [2, 4, 10], "Msol")
    sim["rho"] = SimArray(np.asarray(sim["mass"]), "Msol kpc^-3")
    sim["temp"] = SimArray(10 + xyz[:, 2] * 20, "K")
    return sim


@pytest.fixture
def camera():
    return Camera([1.5, 1, 1], [0, 0, 1], (3, 2), "2000 pc", (3, 2))


def transfer(field):
    return (
        TransferFunction()
        .constant(color="red", strength=np.float32(0.5), weight_field=field, reference="2 Msol kpc^-3")
        .gaussian(field, color="steelblue", center="2 Msol kpc^-3", sigma=0.4, log=True)
        .tophat(field, color=[0.2, 0.1, 0], lower="1 Msol kpc^-3", upper=3.0)
        .opacity(field, reference=5.0, strength=0.25, log=True)
        .dust(field, kappa=SimArray([300, 500, 700], "cm^2 g^-1"))
    )


def test_json_models_preserve_camera_rays_and_transfer_samples(camera):
    perspective = Camera.perspective((2, 1, -1), (0.1, -0.1, 2), (48, 31), 8, (129, 37), near="600 pc", north=(1, 4, 2))
    for original in (perspective, camera):
        settings = json.loads(json.dumps(original.to_dict()))
        restored = Camera.from_dict(settings)
        assert restored.projection == original.projection
        np.testing.assert_array_equal(restored.rays(), original.rays())
        assert restored.to_dict() == original.to_dict()
        with pytest.raises(ValueError):
            Camera.from_dict(dict(settings, version=2))
        with pytest.raises(ValueError):
            Camera.from_dict(dict(settings, projection="invalid"))
        with pytest.raises(ValueError):
            Camera.from_dict(dict(settings, extra=1))
    tf = transfer("rho").dust(
        "rho", kappa=SimArray([0.5, 0.75, 1.25], "kpc^2 Msol^-1"), metallicity_field="Z", dust_to_metals=0.3
    )
    config = json.loads(json.dumps(tf.to_dict()))
    assert TransferFunction.from_dict(config) == tf
    with pytest.raises(ValueError):
        TransferFunction.from_dict(dict(config, version=True))
    with pytest.raises(ValueError):
        TransferFunction.from_dict(dict(config, layers=[{"kind": "__init__"}]))
    with pytest.raises(ValueError):
        TransferFunction.from_dict(dict(config, layers=[dict(config["layers"][-1], kappa=[1, 2, 3])]))


@pytest.mark.parametrize(
    "bad",
    [
        {"version": True},
        {"resolution": [True, 2]},
        {"resolution": [2, 0]},
        {"width": [True, 3.0]},
        {"width": [3, float("nan")]},
        {"normal": [0, 0, 0]},
        {"north": [0, 0, 1]},
        {"center": [0, 2]},
        {"projection": "perspective"},
        {"near": -1, "projection": "perspective"},
        {"depth": float("inf")},
    ],
)
def test_bad_camera_settings(camera, bad):
    with pytest.raises(ValueError):
        Camera.from_dict(dict(camera.to_dict(), **bad))


def test_portable_view_on_named_grid_with_nonstandard_axes(camera):
    from pynbodyext import viz

    z, x, y = np.indices((2, 3, 2))
    rho = 1 + z * 10 + x * 2 + y * 4
    plane = viz.scene(
        {"rho": rho, "temp": 10 + 20 * z},
        edges=(np.arange(3), np.arange(4), np.arange(3)),
        axes=("z", "x", "y"),
        units={"rho": "Msol kpc^-3", "temp": "K"},
    )
    request = viz.view(camera).integral("rho").mean("temp", weight="rho").render(transfer("rho"))
    codec = ValueCodec(portable_only=True)
    encoded = json.loads(json.dumps(codec.encode(request)))
    assert encoded["__kind"] == "view_v1"
    restored = codec.decode(encoded)
    assert restored.to_dict() == request.to_dict()
    result = plane.observe(restored)
    np.testing.assert_allclose(result.image("rho").data, rho.sum(axis=0).T)
    np.testing.assert_allclose(result.image("temp_mean").data, np.average(10 + 20 * z, weights=rho, axis=0).T)
    np.testing.assert_array_equal(result.to_frame().rgb, plane.render(camera, transfer("rho")).rgb)
    assert result.image("rho").units.ratio("Msol kpc^-2") == pytest.approx(1)


def test_one_index_and_independent_weighted_maps(gas, camera, monkeypatch):
    data = VoronoiData.from_gas(gas, "rho", "temp")
    original = VoronoiData.scene
    calls = []

    def tracked(self):
        calls.append(1)
        return original(self)

    monkeypatch.setattr(VoronoiData, "scene", tracked)
    request = (
        view(camera)
        .integral("rho", name="surface")
        .mean("temp", weight="rho", name="T_mass")
        .coverage("temp", name="finite")
        .render(transfer("rho"), bands=("i", "r", "g"))
    )
    result = request.apply(data)
    assert len(calls) == 1
    assert result.geometry == "voronoi"
    assert result.bands.bands == ("i", "r", "g")
    assert set(result.images) == {"surface", "T_mass", "finite"}
    assert result.images["T_mass"].units.ratio("K") == pytest.approx(1)
    near = np.asarray([[1, 3, 5], [5, 7, 9]])
    far = near + 10
    np.testing.assert_allclose(result.images["surface"].data, near + far)
    np.testing.assert_allclose(result.images["T_mass"].data, (near * 10 + far * 30) / (near + far))
    np.testing.assert_array_equal(result.images["finite"].data, 1.0)
    expected = original(data).render(camera, transfer("rho"))
    np.testing.assert_array_equal(result.to_frame().rgb, expected.rgb)
    np.testing.assert_array_equal(result.coverage, expected.coverage)
    np.testing.assert_array_equal(result.transmittance, expected.transmittance)
    scene = original(data)
    repeated = View.from_dict(json.loads(json.dumps(request.to_dict()))).apply(scene)
    assert len(calls) == 1
    np.testing.assert_array_equal(repeated.to_frame().rgb, expected.rgb)


@pytest.mark.parametrize("source", ["bins", "voronoi"])
def test_replay_store_and_image_post(gas, camera, source):
    if source == "bins":
        x, y, z = (Bin1D(k, edges=np.arange(n + 1)) for k, n in zip("xyz", (3, 2, 2), strict=True))
        calc = (z @ x @ y)["mass.sum.density"].volume
        key = "values"
    else:
        calc = VoronoiMeasurement("rho")
        key = "rho"
    request = view(camera).integral(key, name="column")
    scalar = request(calc)
    assert isinstance(scalar, ObservationPlan)
    assert not isinstance(scalar, RenderPlan)
    scalar_value = scalar(gas)
    assert scalar_value.bands is None and scalar_value.transmittance is None
    with pytest.raises(ValueError, match="render"):
        scalar_value.to_frame()
    with pytest.raises((ValueError, KeyError), match="render|band"):
        scalar.band("R")
    tf = transfer(key)
    names = ["z", "g", "r"]
    render = request.render(tf, bands=names)
    names.reverse()
    plan = render(calc)
    assert isinstance(plan, RenderPlan)
    assert plan.signature_key != request.render(tf)(calc).signature_key
    assert plan.signature_key != request.render(tf.opacity(key, reference=2), bands=("z", "g", "r"))(calc).signature_key
    assert plan.signature_key != scalar.signature_key
    copy = CalculatorBase.from_key(plan.signature_key)
    assert copy.signature_key == plan.signature_key
    store = InMemoryResultStore(codec=ValueCodec(portable_only=True))
    measured = copy(gas, store=store)
    saved = plan(gas, store=store, reuse=True)
    assert isinstance(saved, Observation)
    assert saved.bands.bands == ("z", "g", "r")
    assert saved.camera == camera.to_dict()
    assert saved.transfer == tf.to_dict()
    assert saved.projections == measured.projections
    np.testing.assert_allclose(saved.to_frame().rgb, measured.to_frame().rgb)
    np.testing.assert_allclose(saved.images["column"].data, scalar_value.images["column"].data)
    for image, expected in ((plan.image("column"), saved.images["column"]), (plan.band("z"), saved.bands["z"])):
        assert isinstance(image, ImagePlan)
        metric = image.psf(fwhm="500 pc").post.gini()
        assert CalculatorBase.from_key(metric.signature_key)(gas) == pytest.approx(expected.psf(fwhm="500 pc").gini())
    with pytest.raises((KeyError, ValueError), match="absent"):
        plan.image("absent")
    with pytest.raises((KeyError, ValueError), match="absent"):
        plan.band("absent")


def test_invalid_recipes_and_reusable_settings(camera, gas):
    base = view(camera)
    with pytest.raises(ValueError, match="request|select|least"):
        base.apply(VoronoiData.from_gas(gas, "rho"))
    with pytest.raises(ValueError, match="request|select|least"):
        base(VoronoiMeasurement("rho"))
    with pytest.raises(TypeError, match="Camera"):
        view(42)
    with pytest.raises(TypeError, match="TransferFunction"):
        base.render("red")
    with pytest.raises(ValueError, match="band"):
        base.render(transfer("rho"), bands=("g", "g", "r"))
    with pytest.raises(ValueError, match="render|transfer"):
        base.render(transfer("rho")).render(transfer("rho"))
    with pytest.raises(ValueError, match="distinct|duplicate"):
        base.integral("rho", name="a").mean("temp", name="a")
    with pytest.raises(ValueError, match="name"):
        base.mean("temp", weight="")
    with pytest.raises(TypeError, match="volume|Volume"):
        base.integral().apply(np.ones((2, 3)))
    with pytest.raises(ValueError):
        View.from_dict(dict(base.integral("rho").to_dict(), version=-1))


def test_missing_scalar_coverage_is_independent_of_render(camera):
    grid = VolumeData(
        axes=("x", "y", "z"),
        edges=tuple(SimArray(np.arange(n + 1), "kpc") for n in (3, 2, 2)),
        periodic=False,
        include_rightmost=(True,) * 3,
        temp=SimArray(np.broadcast_to([np.nan, 10.0], (3, 2, 2)), "K"),
        rho=SimArray(np.ones((3, 2, 2)), "Msol kpc^-3"),
    )
    request = view(camera).coverage("temp", name="Tpath").mean("temp", weight="rho", name="temperature")
    result = request.render(TransferFunction().constant(color="red").opacity("rho", reference=1, strength=1e4)).apply(
        grid
    )
    assert result.geometry == "cartesian"
    np.testing.assert_allclose(result.images["Tpath"].data, 0.5)
    np.testing.assert_allclose(result.images["temperature"].data, 10)
    np.testing.assert_allclose(result.coverage, 1)
    np.testing.assert_allclose(result.transmittance, 0)


@pytest.mark.data
def test_agora_viz_example_reopens_saved_observation(_test_data, tmp_path):
    from examples.viz_observation import run_example

    snapshot = _test_data / "arepo" / "agora_100.hdf5"
    target = tmp_path / "outputs"
    run_example(snapshot, target, resolution=(48, 24))
    assert (target / "observation.png").read_bytes().startswith(b"\x89PNG")
    assert (target / "analysis.sqlite").is_file()
    assert list((target / "arrays").glob("*.h5"))
    with pytest.raises(FileExistsError):
        run_example(snapshot, target, resolution=(48, 24))
