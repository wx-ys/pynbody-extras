"""Cartesian volume geometry, detached values and replay through the field API."""

from typing import get_type_hints

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray

from pynbodyext.calculate import Bin1D, CalculatorBase, Field3D, FieldJob, Measurement, VolumeData
from pynbodyext.calculate.store.codec import ValueCodec
from pynbodyext.util.camera import Camera


@pytest.fixture
def gas():
    sim = pynbody.new(gas=12)
    xyz = np.indices((3, 2, 2)).reshape(3, -1).T
    sim["pos"] = SimArray(xyz + 0.5, "kpc")
    sim["mass"] = SimArray(1.0 + xyz @ [1, 10, 100], "Msol")
    sim["temp"] = SimArray(2.0 + xyz[:, 2], "K")
    return sim


def bins():
    z = Bin1D("z", edges=[0, 1, 2], alias="height", include_rightmost=False)
    return z @ Bin1D("x", edges=[0, 1, 2, 3]) @ Bin1D("y", edges=[0, 1, 2])


def portable(value):
    codec = ValueCodec(portable_only=True)
    return codec.decode(codec.encode(value))


def test_live_archived_and_replayed_volumes_in_physical_units(gas):
    gas.properties.update(a=0.5, h=0.25)
    gas["pos"].units = "kpc a h^-1"
    gas["mass"].units = "Msol h^-1"
    cube = bins()
    job = cube["mass.sum"]
    assert type(job) is FieldJob
    live = cube(gas)["mass.sum"]
    expected = np.asarray(live).copy() * 4
    recipe = job.volume
    replayed = CalculatorBase.from_key(recipe.signature_key)
    stored = portable(cube.select("mass.sum")(gas))
    for product in (live.volume, stored["mass.sum"].volume, recipe(gas), portable(replayed(gas))):
        assert isinstance(product, VolumeData)
        assert isinstance(product, Measurement)
        assert product["axes"] == ("z", "x", "y")
        assert product["include_rightmost"] == (False, True, True)
        assert product["periodic"] is False
        np.testing.assert_allclose(product["edges"][1].in_units("pc"), [0, 2000, 4000, 6000])
        values = product["values"]
        assert values.sim is None and not np.shares_memory(values, live)
        np.testing.assert_allclose(values.in_units("Msol"), expected)


def test_multiple_fields_are_aligned_without_mutating_the_original(gas):
    grid = bins()(gas)
    mass, temp = grid["mass.sum"], grid["temp.mean"]
    single = temp.volume
    pair = single.with_field("mass", mass)
    assert "mass" not in single
    np.testing.assert_array_equal(pair["mass"], mass)
    named = VolumeData.from_fields(periodic=True, temp=temp, mass=mass)
    assert named["periodic"] is True
    np.testing.assert_array_equal(named["temp"], temp)
    for name in ("axes", "values", "mass", ""):
        with pytest.raises(ValueError):
            pair.with_field(name, mass)
    with pytest.raises(ValueError):
        VolumeData.from_fields()
    with pytest.raises(TypeError):
        VolumeData.from_fields(temp=np.zeros((2, 3, 2)))


def test_volume_requires_complete_cartesian_geometry(gas):
    z, x, y = bins().axes_specs
    assert not hasattr(z["count"], "volume")
    assert not hasattr((z @ x)["count"], "volume")
    cube = bins()(gas)["count"]
    with pytest.raises(ValueError, match="whole bin grid"):
        _ = cube.T.volume
    with pytest.raises(ValueError, match="Cartesian"):
        _ = (z @ x @ Bin1D("r", edges=[0, 2, 4], alias="y"))(gas)["count"].volume
    with pytest.raises(ValueError, match="continuous"):
        _ = (z @ x @ Bin1D("y", lows=[0, 1.5], highs=[1, 2]))(gas)["count"].volume
    for other in (y @ x @ z, z @ x @ Bin1D("y", edges=[0, 1.2, 2]), Bin1D("z", edges=[0, 1, 2]) @ x @ y):
        with pytest.raises(ValueError, match="align"):
            cube.volume.with_field("other", other(gas)["count"])


def test_scalar_projection(gas):
    from pynbodyext.plot.image import ImageData

    assert get_type_hints(Field3D.volume.fget)["return"] is VolumeData
    assert get_type_hints(VolumeData.project)["return"] is ImageData
    result = bins()(gas)
    volume = result["temp.mean"].volume.with_field("density", result["mass.sum.density"])
    camera = Camera([1.5, 1, 1], [0, 0, 1], (3, 2), 2, (3, 2))
    image = volume.project(camera, field="density")
    assert image.shape == (2, 3)
    np.testing.assert_allclose(image.data, [[102, 104, 106], [122, 124, 126]])
    assert image.units.ratio("Msol kpc^-2") == pytest.approx(1)
    mean = volume.project(camera, statistic="mean", weight_field="density")
    assert mean.data[0, 0] == pytest.approx((2 + 3 * 101) / 102)


def test_render_stored_volume(gas):
    from pynbodyext.imaging.volume import RenderResult, TransferFunction

    assert get_type_hints(VolumeData.render)["return"] is RenderResult
    volume = bins()["temp.mean"].volume(gas)
    camera = Camera([1.5, 1, 1], [0, 0, 1], (3, 2), 2, (3, 2))
    tf = TransferFunction().constant(color="red", weight_field="values", reference="1 K")
    frame = portable(volume).render(camera, tf, batch_size=1)
    assert frame.rgb.shape == (2, 3, 3)
    assert np.all(frame.rgb[..., 0] > 0)
    np.testing.assert_array_equal(frame.rgb[..., 1:], 0)
