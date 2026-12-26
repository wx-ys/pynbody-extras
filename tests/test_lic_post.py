"""Check that a replayable LIC texture selects both components on one measured grid."""

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray

from pynbodyext import viz
from pynbodyext.calculate import Bin1D, CalculatorBase, ImagePlan, Post
from pynbodyext.calculate.store import ValueCodec
from pynbodyext.imaging import image
from pynbodyext.properties import VoronoiMeasurement


@pytest.fixture
def lic():
    operation = Post.for_family("value")["lic"]
    from pynbodyext.extensions.posts.lic import LineIntegralConvolution

    assert operation is LineIntegralConvolution
    return operation


def test_saved_components_keep_orientation_and_replay_as_image(lic):
    sim = pynbody.new(gas=24)
    x, y = np.indices((6, 4)).reshape(2, -1) + 0.5
    sim["pos"] = SimArray(np.column_stack((x, y, x * 0)), "kpc")
    sim["vel"] = SimArray(np.column_stack((2 - y, x - 3, x * 0)), "km s^-1")
    plane = Bin1D("x", 0, 6, 6) @ Bin1D("y", 0, 4, 4)
    source = plane.select("vx.mean", "vy.mean")
    codec = ValueCodec(portable_only=True)
    saved = codec.decode(codec.encode(source(sim)))
    options = {"steps": 3, "step": 0.5, "kernel": "box", "seed": 17}
    op = lic("vx.mean", "vy.mean", **options)
    expected = image.line_integral_convolution(saved["vx.mean"].image, saved["vy.mean"].image, **options)
    assert expected.shape == (4, 6) and np.isfinite(expected.data).all()
    plan = op(source)
    assert isinstance(plan, ImagePlan) and plan.operation == "value.lic"
    assert plan.signature_key != lic("vx.mean", "vy.mean", **{**options, "seed": 18})(source).signature_key
    assert plan.signature_key != lic("vy.mean", "vx.mean", **options)(source).signature_key
    restored = CalculatorBase.from_key(plan.signature_key)
    assert isinstance(restored, ImagePlan)
    for result in (op.apply(saved), plan(sim), restored(sim), codec.decode(codec.encode(op.apply(saved)))):
        np.testing.assert_array_equal(result.data, expected.data)
        assert result.extent == expected.extent and result.ops == expected.ops
    with pytest.raises(KeyError, match="vy.mean"):
        op.apply(saved.select("vx.mean"))
    with pytest.raises(TypeError, match="SavedBins"):
        op.apply(plane(sim))
    with pytest.raises(ValueError, match="2-D"):
        op.apply(Bin1D("x", 0, 6, 6).select("vx.mean", "vy.mean")(sim))


def test_observation_components_replay_with_camera(lic):
    sim = pynbody.new(gas=2)
    sim["pos"] = SimArray([[0, 0, -0.5], [0, 0, 0.5]], "kpc")
    sim["vel"] = SimArray([[1, 2, 3], [4, 5, 6]], "km s^-1")
    sim["rho"] = SimArray([1, 2], "Msol kpc^-3")
    camera = viz.Camera((0, 0, 0), (0, 0, 1), (6, 4), 2, (6, 4), north=(1, 0, 0))
    view = (
        viz.view(camera)
        .vector("vel", components=("vx", "vy", "vz"))
        .mean("vel.horizontal", weight="rho", name="u")
        .mean("vel.vertical", weight="rho", name="v")
    )
    source = view(VoronoiMeasurement(("vx", "vy", "vz", "rho")))
    obs = source(sim)
    expected = image.line_integral_convolution(obs.image("u"), obs.image("v"))
    op = lic("u", "v")
    np.testing.assert_array_equal(op.apply(obs).data, expected.data)
    replay = CalculatorBase.from_key(op(source).signature_key)
    np.testing.assert_array_equal(replay(sim).data, expected.data)
    with pytest.raises(KeyError, match="missing"):
        lic("u", "missing").apply(obs)


def test_radial_detector_needs_a_lens_mapping(lic):
    camera = viz.Camera.perspective((0, 0, 0), (0, 0, 1), 45, 2, (6, 4))
    mesh = viz.VoronoiVolume([[0, 0, 1]], vx=[1], vy=[2], vz=[3])
    view = viz.view(camera).vector("vel", components=("vx", "vy", "vz"))
    obs = view.mean("vel.horizontal", name="u").mean("vel.vertical", name="v").apply(mesh)
    with pytest.raises(ValueError, match="orthographic"):
        lic("u", "v").apply(obs)


@pytest.mark.parametrize("keys", [("", "v"), ("u", " "), (5, "v")])
def test_require_static_component_names(lic, keys):
    with pytest.raises(ValueError, match="name"):
        lic(*keys)


@pytest.mark.parametrize("setting", [{"steps": 0}, {"step": 1.1}, {"kernel": "unknown"}, {"seed": -1}])
def test_reject_invalid_settings_before_binding(lic, setting):
    with pytest.raises(ValueError):
        lic("u", "v", **setting)
