"""Measure stellar mass, discrete half-mass radius and a projected mass map.

Run from the pynbody-extras checkout with uv run --no-sync python examples/first_analysis.py.
This example requires only the Python calculation and numerical imaging paths.
It writes no files. Real snapshots must be centred and periodically unwrapped first.
"""

import numpy as np
import pynbody
from pynbody.array import SimArray

from pynbodyext import viz
from pynbodyext.calculate import Bin1D, CalculatorBase, Pipeline
from pynbodyext.filters import FamilyFilter, Sphere
from pynbodyext.properties import InertiaTensor, ParamContain, ParamSum, PrincipalAxes


def sample():
    """Centred example. One dark particle and the outermost star must not contribute."""
    sim = pynbody.new(dm=1, star=7)
    sim["pos"] = SimArray(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
            [0.0, -2.0, 0.0],
            [0.0, 0.0, 5.0],
            [0.0, 0.0, -5.0],
            [40.0, 0.0, 0.0],
        ],
        "kpc",
    )
    sim["mass"] = SimArray([500.0, 30.0, 30.0, 15.0, 15.0, 5.0, 5.0, 250.0], "Msol")
    return sim


def main():
    sim = sample()

    # 1. Define the population once, then ask a single physical question.
    selected = FamilyFilter("star") & Sphere("30 kpc")
    total = ParamSum("mass")
    direct = total.filter(selected)(sim)
    print("Stellar mass within 30 kpc [Msol]", float(direct.in_units("Msol")))

    # 2. Reuse the selection for every branch and compare two equivalent estimators.
    # icdf50 is the first 3D sampled radius reaching half the selected stellar mass.
    radial = Bin1D("r", 0, "30 kpc", 1)
    half_mass = ParamContain(method="inverted_cdf")
    tensor = InertiaTensor()
    plan = Pipeline(
        {
            "mass": total,
            "r50": half_mass,
            "r50_bin": radial["r.icdf50@mass"],
            "tensor": tensor,
            "axes": PrincipalAxes(source=tensor),
        }
    ).filter(selected)
    result = plan.run(sim)
    radius = result.value["r50"].in_units("kpc")
    print("Discrete stellar half-mass radius [kpc]", float(radius))
    moments, axes = result.value["axes"]
    print("Principal moments [Msol kpc^2]", moments.in_units("Msol kpc^2").tolist())

    # 3. Build a map of mass per pixel for the same selection. No display is needed.
    xy = Bin1D("x", "-30 kpc", "30 kpc", 12) @ Bin1D("y", "-30 kpc", "30 kpc", 8)
    pixels = xy["mass.sum"].filter(selected)(sim)
    image = viz.image(pixels)
    print("Image shape (y, x)", image.data.shape)

    # 4. Rebuild a trusted local recipe, then compare the physical results.
    replay = CalculatorBase.from_key(plan.signature_key)
    repeat = replay(sim)
    np.testing.assert_allclose(direct.in_units("Msol"), 100.0)
    np.testing.assert_allclose(result.value["mass"].in_units("Msol"), 100.0)
    np.testing.assert_allclose(repeat["r50"].in_units("kpc"), 1.0)
    np.testing.assert_allclose(result.value["r50_bin"].in_units("kpc"), [float(radius)])
    np.testing.assert_allclose(radius, 1.0)
    np.testing.assert_allclose(axes.T @ axes, np.eye(3), atol=1e-12)
    np.testing.assert_allclose(np.nansum(image.data), 100.0)
    assert image.data.shape == (8, 12)


if __name__ == "__main__":
    main()
