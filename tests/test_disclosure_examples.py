"""Execute member examples returned to a reader with the advertised inputs."""

import doctest

import numpy as np
import pynbody

from pynbodyext import disclose, viz
from pynbodyext.calculate import Bin1D
from pynbodyext.properties import EvolutionEvent, PPVCube, clump_tree, xray_band_table


def exercise(owner, names, **inputs):
    for name in names:
        path = "pynbodyext." + owner + "." + name
        page = disclose(path, level=4)
        assert page["origin"] == "member"
        test = doctest.DocTestParser().get_doctest(page["content"], inputs, path, path, 0)
        result = doctest.DocTestRunner().run(test)
        assert result.failed == 0 and result.attempted == len(test.examples) > 0


def test_geometry_and_signed_change():
    exercise("calculate.BinAxis", ["annulus_area", "shell_volume"])
    event = EvolutionEvent("crossing", (1, 2), None, None, 8, 2, None, None, None)
    from_zero = EvolutionEvent("crossing", (1, 2), None, None, 0, 2, None, None, None)
    exercise("properties.EvolutionEvent", ["delta", "fractional_change"], event=event, from_zero=from_zero)


def test_nested_groups():
    tree = clump_tree({"labels": [[1, 1, 0], [0, 2, 0]], "level": [0, 1], "parent": [0, 1]})
    exercise("properties.ClumpTree", ["children", "ancestors", "mask"], tree=tree, mass=np.arange(3.0))


def test_slit_and_spectrum():
    gas = pynbody.new(gas=2)
    gas["pos"].units, gas["vel"].units, gas["mass"].units = "kpc", "km s^-1", "Msol"
    gas["x"][:] = [0.5, 1.5]
    gas["mass"][:] = [2, 4]
    bins = Bin1D("x", edges=[0, 1, 2]) @ Bin1D("y", edges=[0, 1])
    plan = PPVCube(bins, [-2, -1, 0, 1, 2])
    exercise(
        "properties.PPVCube", ["spectrum", "position_velocity"], gas=gas, plan=plan, mask=np.ones((2, 1), dtype=bool)
    )


def test_band_ratio():
    table = xray_band_table(
        [1e5, 1e7], [0.5, 1, 2, 4], np.full((2, 3), 1e-23), bands={"soft": (0.5, 1), "hard": (1, 3)}
    )
    camera = viz.Camera((0, 0, 0), (0, 0, 1), (3, 1), 2, (3, 2))
    sky = viz.xray_maps(camera, [[0, 0, 0]], table, temperature=[1e6], electron_density=[2], hydrogen_density=[1])
    exercise("viz.XRayMaps", ["hardness"], sky=sky)


def test_gravity_definitions_and_examples():
    from native_helpers import require_native

    require_native()
    from pynbodyext.gravity import Gravity, KernelKind

    solver = Gravity(np.array([[0.0, 0.0, 0.0]]), np.array([2.0]))
    for method in ("direct", "tree"):
        for quantity, expected in (("potentials", [-1.0]), ("accelerations", [[-0.5, 0.0, 0.0]])):
            name = method + "_" + quantity
            page = disclose("pynbodyext.gravity.Gravity." + name, level=3)
            assert page["origin"] == "member" and "G = 1" in page["content"]
            exercise("gravity.Gravity", [name], g=solver, np=np, KernelKind=KernelKind)
            measured = getattr(solver, name)(np.array([[2.0, 0.0, 0.0]]))
            np.testing.assert_allclose(measured, expected)
