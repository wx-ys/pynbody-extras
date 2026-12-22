"""Cross the grid, physical scene and image boundaries with replayable operations."""

from dataclasses import dataclass

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray

from pynbodyext.calculate import (
    Bin1D,
    Bin2D,
    Bin3D,
    BoundPost,
    CalculatorBase,
    ImagePlan,
    VolumeData,
    VolumePlan,
    VolumePost,
)
from pynbodyext.calculate.bins.volumes import AsVolume
from pynbodyext.properties import Camera, VoronoiMeasurement


@pytest.fixture
def gas():
    sim = pynbody.new(gas=24)
    xyz = np.indices((4, 3, 2)).reshape(3, -1).T
    sim["pos"] = SimArray(xyz + 0.5, "kpc")
    sim["mass"] = SimArray(1.0 + xyz @ [1, 10, 100], "Msol")
    sim["rho"] = SimArray(1.0 + xyz @ [1, 10, 100], "Msol kpc^-3")
    return sim


def axes():
    return tuple(Bin1D(a, edges=np.arange(n + 1)) for a, n in zip("xyz", (4, 3, 2), strict=True))


def replay(plan):
    copy = CalculatorBase.from_key(plan.signature_key)
    assert copy.signature_key == plan.signature_key
    return copy


def test_legacy_bound_post_and_new_plan(gas):
    x, y, z = axes()
    job = Bin3D(z, x, y)["mass.sum"]
    original = AsVolume()(job)
    assert type(original) is BoundPost
    assert original.operation == "value.as_volume"
    assert isinstance(job.volume, VolumePlan)
    np.testing.assert_array_equal(replay(original)(gas)["values"], replay(job.volume)(gas)["values"])


def test_chain_grid_to_image(gas):
    x, y, z = axes()
    plan = Bin3D(z, x, y)["mass.sum.density"].volume
    source = plan(gas)
    result = plan.smooth("250 pc").gradient("x")
    assert isinstance(result, VolumePlan)
    projected = result.slice("z", -1)
    assert isinstance(projected, ImagePlan)
    expected = source.post.smooth(sigma=0.25).post.gradient(axis="x").slice("z", -1)
    np.testing.assert_allclose(replay(projected)(gas).data, expected.data)
    measured = projected.psf(fwhm=0.8).gini()
    assert replay(measured)(gas) == pytest.approx(expected.post.psf(fwhm=0.8).post.gini())
    np.testing.assert_allclose(source.gradient("x")["values"], 1)


@pytest.mark.parametrize("perspective", [False, True])
def test_projection_replays_with_exact_camera_geometry(gas, perspective):
    x, y, z = axes()
    camera = (
        Camera.perspective((2, 1.5, -2), (0.1, -0.1, 2), (40, 35), 6, (4, 3), near="100 pc", north=(1, 4, 2))
        if perspective
        else Camera((2, 1.5, 1), (0, 0, 1), (4, 3), 2, (4, 3))
    )
    plan = Bin3D(y, z, x)["mass.sum.density"].volume
    for node in (plan, VoronoiMeasurement(fields=("rho",))):
        bound = node.project(camera)
        assert isinstance(bound, ImagePlan)
        expected = node(gas).project(camera)
        result = replay(bound)(gas)
        np.testing.assert_array_equal(result.data, expected.data)
        np.testing.assert_array_equal(result.x_edges, expected.x_edges)
        assert replay(bound.gini())(gas) == pytest.approx(expected.post.gini())
        assert bound.signature_key != node.project(camera, statistic="mean").signature_key
    np.testing.assert_array_equal(
        replay(plan.post.project(camera=camera))(gas).data, plan(gas).post.project(camera=camera).data
    )
    if not perspective:
        direct = Bin2D(x, y)["mass.sum.density"].image(gas)
        np.testing.assert_allclose(plan.project(camera)(gas).data, direct.data)


def test_volume_plugin_isolates_inputs_and_replays(gas):
    @dataclass(frozen=True)
    class Peak(VolumePost[float], name="grid_peak_test"):
        field: str = "values"

        def process(self, value: VolumeData) -> float:
            assert not value[self.field].flags.writeable
            assert not value.edges[0].flags.writeable
            return float(np.max(value.pop(self.field)))

    source = Bin3D(*axes())["mass.sum"].volume
    data = source(gas)
    assert "grid_peak_test" in dir(data.post)
    assert data.post.grid_peak_test() == replay(Peak()(source))(gas) == 124
    assert data["values"].flags.writeable
    with pytest.raises(TypeError, match="VolumeData"):
        Peak().apply(data["values"])
    with pytest.raises(TypeError, match="Camera"):
        source.project("xy")
