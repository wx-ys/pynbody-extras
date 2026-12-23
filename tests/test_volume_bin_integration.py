"""Check consistent geometry, units and image operations across volume entry points."""

import subprocess
import sys

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray

from pynbodyext.calculate import Bin1D, Bin2D, Bin3D, CalculatorBase
from pynbodyext.calculate.store.codec import ValueCodec
from pynbodyext.properties import OffAxisProjection


@pytest.fixture
def gas():
    sim = pynbody.new(gas=12)
    xyz = np.indices((3, 2, 2)).reshape(3, -1).T
    sim["pos"] = SimArray(xyz + 0.5, "kpc")
    sim["mass"] = SimArray(1.0 + xyz @ [1, 10, 100], "Msol")
    return sim


def test_surface_density_image_plans_match_for_aligned_unit_cells(gas):
    x, y, z = (Bin1D(axis, edges=SimArray(np.arange(n + 1), "kpc")) for axis, n in zip("xyz", (3, 2, 2), strict=True))
    direct = Bin2D(x, y)["mass.sum.density"].image
    volume = Bin3D(z, x, y)["mass.sum.density"].volume
    projected = OffAxisProjection(
        center=(1.5, 1, 1), normal=(0, 0, 1), width=(3, 2), depth=2, resolution=(3, 2), source=volume
    ).image()
    codec = ValueCodec(portable_only=True)
    for plan in (direct, projected):
        image = codec.decode(codec.encode(plan(gas)))
        np.testing.assert_allclose(image.data, [[102, 104, 106], [122, 124, 126]])
        assert pynbody.units.Unit(image.units).ratio("Msol kpc^-2") == pytest.approx(1)
        replay = CalculatorBase.from_key(plan.post.gini().signature_key)
        assert replay(gas) == pytest.approx(image.post.gini())
    np.testing.assert_allclose(projected(gas).x_edges, direct(gas).x_edges - 1.5)


def test_projection_recipe_accepts_scalar_pynbody_width(gas):
    x, y, z = (Bin1D(k, edges=[0, 1, 2]) for k in "xyz")
    source = Bin3D(x, y, z)["mass.sum.density"].volume
    plan = OffAxisProjection((1, 1, 1), (0, 0, 1), pynbody.units.Unit("2000 pc"), 2, (2, 2), source=source).image()
    image = CalculatorBase.from_key(plan.signature_key)(gas)
    np.testing.assert_allclose(image.x_edges, [-1, 0, 1])
    np.testing.assert_allclose(image.data, [[102, 104], [122, 124]])


@pytest.mark.parametrize("name", ["center", "normal", "width", "depth", "resolution", "north"])
def test_projection_cannot_freeze_masked_camera_settings(name):
    params = {
        "center": [0, 0, 0],
        "normal": [0, 0, 1],
        "width": 2,
        "depth": 1,
        "resolution": (3, 2),
        "north": [0, 1, 0],
    }
    params[name] = np.ma.array(params[name], mask=True)
    x, y, z = (Bin1D(k, edges=[0, 1]) for k in "xyz")
    with pytest.raises(ValueError, match="mask"):
        OffAxisProjection(**params, source=Bin3D(x, y, z)["mass.sum.density"].volume)


@pytest.mark.parametrize(
    "bounds",
    [
        {"edges": SimArray([0, 1000, 2000, 3000], "pc")},
        {"lows": SimArray([0, 1000], "pc"), "highs": [1000, 2000]},
        {"lows": [0, 1000], "highs": SimArray([1000, 2000], "pc")},
    ],
)
def test_cartesian_units_checked_before_detaching(gas, bounds):
    x = Bin1D("x", **bounds)
    y, z = Bin1D("y", edges=[0, 1, 2]), Bin1D("z", edges=[0, 1, 2])
    cube = Bin3D(x, y, z)
    for plan in (cube["mass.sum"].volume, cube.select("mass.sum"), Bin2D(x, y)["mass.sum"].image):
        with pytest.raises(ValueError, match="units"):
            plan(gas)


@pytest.mark.parametrize("calculate_first", [True, False])
def test_first_voronoi_projection_has_post_view_in_both_import_orders(calculate_first):
    script = f"""
import sys
if {calculate_first}:
    import pynbodyext.calculate
    assert 'pynbodyext.plot.image' not in sys.modules
from pynbodyext.imaging.volume import Camera, VoronoiVolume
scene = VoronoiVolume([[0, 0, 0], [1, 0, 0]], values=[1, 3])
image = scene.project(Camera([0.5, 0, 0], [0, 0, 1], 2, 1, (2, 3)))
if not {calculate_first}:
    assert 'pynbodyext.calculate' not in sys.modules
    import pynbodyext.calculate
assert 'gini' in dir(image.post)
assert image.post.gini() == image.gini() > 0
"""
    subprocess.run([sys.executable, "-c", script], check=True)
