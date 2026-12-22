"""Wide observations mask the unused detector while retaining their recipes."""

import numpy as np
import pytest

from pynbodyext import viz
from pynbodyext.calculate import Bin1D, Bin3D, CalculatorBase
from pynbodyext.calculate.store import ValueCodec


@pytest.mark.parametrize("geometry", ["cartesian", "voronoi"])
def test_fisheye_detector_consistency(geometry):
    cam = viz.Camera.fisheye([0, 0, 0], [0, 0, 1], 2, (12, 12))
    tf = viz.TransferFunction().constant(color="white").opacity("rho", reference=1)
    if geometry == "cartesian":
        gas = viz.grid({"rho": np.ones((1, 1, 1))}, edges=([-3, 3],) * 3)
    else:
        gas = viz.VoronoiVolume([[0, 0, 0]], rho=[1])
    mask = cam.valid_pixels.T
    assert not mask.all()
    view = viz.view(cam).integral("rho").coverage("rho").render(tf)
    observed = viz.scene(gas).observe(view)
    for image in (gas.project(cam, field="rho"), observed.image("rho")):
        assert np.isnan(image.data[~mask]).all()
        np.testing.assert_allclose(image.data[mask], 2)
    for image in (gas.project(cam, field="rho", statistic="coverage"), observed.image("rho_coverage")):
        np.testing.assert_allclose(image.data, mask)
    for frame in (gas.render(cam, tf), observed.to_frame()):
        assert np.all(frame.transmittance[~mask] == 1)
        assert np.all(frame.rgb[~mask] == 0)
        np.testing.assert_allclose(frame.coverage, mask)
    labels = viz.mesh_slice(gas, cam, field="rho")
    np.testing.assert_array_equal(labels.cell_ids >= 0, mask)
    with pytest.raises(ValueError, match="aperture"):
        viz.ray_profile(gas, cam, pixel=(0, 0))


@pytest.mark.parametrize("kind", ["fisheye", "panorama"])
def test_wide_view_projection_recipe_and_store(kind, tmp_path):
    cam = getattr(viz.Camera, kind)([0, 0, 0], [1, 0, 0], 2, 16)
    volume = Bin3D(*(Bin1D(k, -3, 3, 3) for k in "xyz"))["mass.sum.density"].volume
    view = viz.view(cam).integral().render(viz.TransferFunction().constant(color="red"))
    for calc in (volume.project(cam), view(volume)):
        assert CalculatorBase.from_key(calc.signature_key).signature_key == calc.signature_key
    plan = viz.scene(viz.grid(np.ones((1, 1, 1)), edges=([-3, 3],) * 3))
    result = plan.observe(view)
    codec = ValueCodec(portable_only=True)
    store = viz.HDF5Storage(tmp_path)
    for copy in (codec.decode(codec.encode(result)), store.read(store.write(result))):
        restored = copy.to_frame().camera
        assert restored.to_dict() == cam.to_dict()
        np.testing.assert_equal(restored.valid_pixels, cam.valid_pixels)
        np.testing.assert_allclose(restored.rays(), cam.rays())
