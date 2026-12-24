"""Follow a first stellar measurement into reusable, versioned science paths."""

import runpy
from pathlib import Path

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray

from pynbodyext import disclose
from pynbodyext.calculate import Bin1D
from pynbodyext.properties import RotationCurve


@pytest.mark.parametrize(
    ("phrase", "entry"),
    [
        ("half mass radius", "properties.ParamContain"),
        ("恒星半质量半径", "properties.ParamContain"),
        ("rotation support", "properties.KappaRot"),
        ("旋转支撑", "properties.KappaRot"),
        ("气体质量流率", "properties.RadialMassFlux"),
        ("SPH camera", "viz.scene"),
        ("SPH 相机", "viz.scene"),
    ],
)
def test_science_question_finds_the_relevant_definition(phrase, entry):
    hits = disclose(query=phrase, routes=True, limit=3)["children"]
    match = next((row for row in hits if row["entry"] == f"pynbodyext.{entry}"), None)
    assert match is not None, hits
    page = disclose(match["path"], level=2)
    assert page["lang"] == "en" and page["assessment"]["status"] == "verify"
    if entry == "viz.scene":
        assert ".sph(" in disclose(match["path"], section="Example")["content"]
        assert "smooth" in page["details"]["requires"]
    if entry == "properties.ParamContain":
        assert "inverted_cdf" in disclose(match["path"], level=3)["content"]


def test_intro_script_and_both_guides_use_the_same_checked_recipe():
    example = runpy.run_path("examples/first_analysis.py")
    example["main"]()
    blocks = []
    for path in ("README.md", "README.zh-CN.md"):
        text = Path(path).read_text(encoding="utf-8")
        assert "examples/first_analysis.py" in text
        (block,) = [
            part.split("```")[0] for part in text.split("```python\n")[1:] if "inverted_cdf" in part.split("```")[0]
        ]
        blocks.append(block)
        env = {"sim": example["sample"]()}
        exec(block, env)
        assert float(env["result"].value["mass"].in_units("Msol")) == 100
        assert float(env["result"].value["r50"].in_units("kpc")) == 1
    assert blocks[0] == blocks[1]


def test_equivalent_spherical_rotation_columns_agree_with_particle_calculator():
    sim = pynbody.new(star=5)
    sim["pos"] = SimArray(np.c_[[0.25, 1.5, 2.5, 3.5, 4.5], np.zeros((5, 2))], "kpc")
    sim["mass"] = SimArray([2.0, 1.0, 3.0, 5.0, 6.0], "Msol")
    axis = Bin1D("r", edges=[0.0, 2.0, 4.0, 6.0])
    q = axis.queries.rotation_curve()
    grid = axis(sim)
    curve = RotationCurve(axis)(sim)
    np.testing.assert_allclose(curve["enclosed_mass"].in_units("Msol"), [2.0, 6.0, 17.0])
    for name in ("v_circ", "omega", "kappa", "kappa_squared", "enclosed_mass"):
        field = getattr(q, name)
        for value in (grid[field], axis[field](sim)):
            np.testing.assert_allclose(value.in_units(curve[name].units), curve[name], equal_nan=True)
