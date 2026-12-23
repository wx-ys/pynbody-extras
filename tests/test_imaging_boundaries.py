"""Check the separation between measurements, display-only work and the import graph."""

import subprocess
import sys

import numpy as np
import pytest
from pynbody.array import SimArray

from pynbodyext import viz


def test_scalar_observation_and_posts_leave_plotting_unloaded():
    script = """
import sys
import numpy as np
import pynbody
from pynbody.array import SimArray
from pynbodyext import viz
from pynbodyext.calculate import Bin1D
from pynbodyext.calculate.store.codec import ValueCodec

def check():
    assert not {'matplotlib', 'pynbodyext.plot', 'sqlalchemy'}.intersection(sys.modules)

check()
cam = viz.Camera((1, 1.5, 2), (0, 0, 1), (2, 3), 4, (2, 3))
grid = viz.grid(np.ones((2,3,4)), edges=tuple(np.arange(n+1) for n in (2,3,4)), axes=("x","y","z"))
request = viz.view(cam).integral(name="column")
result = viz.scene(grid).observe(request)
check()
codec = ValueCodec(portable_only=True)
restored = codec.decode(codec.encode(result))
image = restored.image("column")
assert type(restored) is viz.Observation and type(image) is viz.ImageData
assert image.post.gini() == image.gini() == 0.0
np.testing.assert_allclose(image.psf(fwhm=1.0).data, 4.0)
assert repr(image)
check()

# The same gas can be measured without selecting a display backend. One
# generator per unit cube makes each Voronoi column equal the binned sum.
gas = pynbody.new(gas=24)
ijk = np.indices((4, 3, 2)).reshape(3, -1).T
values = 1.0 + ijk @ [1, 10, 100]
gas["pos"] = SimArray(ijk + 0.5 - [2, 1.5, 1], "kpc")
gas["mass"] = SimArray(values, "Msol")
gas["rho"] = SimArray(values, "Msol kpc^-3")
gas["smooth"] = SimArray(np.full(24, 0.38), "kpc")
x = Bin1D("x", "-2 kpc", "2 kpc", 4)
y = Bin1D("y", "-1.5 kpc", "1.5 kpc", 3)
bins = (x @ y)(gas)
binned = viz.image(bins, key="mass.sum.density")
sph = bins.sph_render(wrap=False)["mass.density"].image
camera = viz.Camera((0, 0, 0), (0, 0, 1), (4, 3), 2, (4, 3))
mesh = viz.scene(gas).voronoi(fields=("rho",))
column = mesh.observe(viz.view(camera).integral("rho", name="column")).image("column")
assert all(type(m) is viz.ImageData and m.shape == (3, 4) for m in (binned, sph, column))
np.testing.assert_allclose(column.data, binned.data)
np.testing.assert_allclose(column.data[0], [102, 104, 106, 108])
assert np.isfinite(sph.data).all() and sph.units == column.units
check()
assert image.display.draw().get_extent() is not None
assert "pynbodyext.plot" in sys.modules
"""
    subprocess.run([sys.executable, "-c", script], check=True)


def test_off_centre_subview_preserves_roll_and_original_request():
    camera = viz.Camera([1, 2, 3], [1, 2, 3], (40, 20), 12, (80, 40), north=[-2, 2, 1])
    request = viz.view(camera).vector("v", components=("vx", "vy", "vz")).query("v.los.mean@rho")
    before = request.to_dict()
    child = request.subview(SimArray([2000, 6000, -3000, -1000], "pc"), resolution=(40, 20))
    assert request.to_dict() == before
    assert child.projections == request.projections and child.vectors == request.vectors
    cam = child.camera
    assert cam.resolution == (40, 20) and cam.depth == camera.depth
    for attr in ("horizontal", "vertical", "normal"):
        np.testing.assert_array_equal(getattr(cam, attr), getattr(camera, attr))
    np.testing.assert_allclose(cam.center, camera.center + 4 * camera.horizontal - 2 * camera.vertical)
    np.testing.assert_allclose(cam.edges[0][[0, -1]], [-2, 2])
    np.testing.assert_allclose(cam.edges[1][[0, -1]], [-1, 1])
    assert cam.to_dict() == camera.subview(("2 kpc", 6, -3, -1), resolution=(40, 20)).to_dict()
    assert viz.View.from_dict(child.to_dict()).to_dict() == child.to_dict()


@pytest.mark.parametrize("roi", [(0, 1, 2), (0, np.nan, 1, 2), (0, 1, 2, 2), (1, 0, 0, 1), (-3, 1, -1, 1)])
def test_invalid_subview(roi):
    cam = viz.Camera([0, 0, 0], [0, 0, 1], 4, 4, 4)
    with pytest.raises(ValueError):
        cam.subview(roi, resolution=8)


def test_subview_rejects_radial_lens():
    camera = viz.Camera.perspective((1, 1, 1), (1, 1, 1), 45, 2, 12)
    with pytest.raises(ValueError, match="orthographic"):
        camera.subview((-0.1, 0.1, -0.1, 0.1), resolution=8)


def test_resampling_an_off_axis_patch_preserves_coincident_rays_and_has_its_own_recipe():
    from pynbodyext.calculate import Bin1D, Bin3D, CalculatorBase

    edges = tuple(np.arange(n + 1) for n in (8, 6, 4))
    x, y, z = np.indices((8, 6, 4))
    volume = viz.grid(1.0 + 100 * x + 10 * y + z, edges=edges, axes=tuple("xyz"), units="Msol kpc^-3")
    scene = viz.scene(volume)
    cam = viz.Camera((4, 3, 2), (1, 2, 4), (6, 4), 3, (6, 4), north=(1, -1, 0))
    parent = viz.view(cam).integral(name="column")
    child = parent.subview((-2, 1, 0, 2), resolution=(15, 10))
    coarse = scene.observe(parent).image("column")
    fine = scene.observe(child).image("column")
    assert fine.shape == (10, 15) and fine.units == coarse.units
    # Every fifth ray through the central subpixel hits a parent pixel centre.
    np.testing.assert_allclose(fine.data[2::5, 2::5], coarse.data[2:4, 1:4], rtol=1e-12)

    cube = Bin3D(Bin1D("x", 0, 8, 8), Bin1D("y", 0, 6, 6), Bin1D("z", 0, 4, 4))["mass.sum.density"].volume
    bound = viz.scene(cube)
    original = bound.observe(parent).signature_key
    resampled = bound.observe(child).signature_key
    assert resampled != original
    assert CalculatorBase.from_key(resampled).signature_key == resampled
    assert bound.observe(parent).signature_key == original
