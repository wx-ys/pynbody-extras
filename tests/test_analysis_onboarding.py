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
    ("phrase", "name"),
    [("half-mass radius", "ParamContain"), ("ordered rotation", "KappaRot"), ("RadialMassFlux", "RadialMassFlux")],
)
def test_science_question_finds_the_relevant_definition(phrase, name):
    key = "calculator/" + name
    assert key in disclose(kind="calculator", query=phrase)
    assert disclose(key, level=2)["entry"] == "pynbodyext.properties." + name
    if name == "ParamContain":
        assert "inverted_cdf" in disclose(key, level=3)["content"]


def test_sph_scientific_prerequisites_travel_with_the_api():
    assert ".sph(" in disclose("pynbodyext.viz.scene", section="Example")["content"]
    assert "smoothing" in disclose("pynbodyext.viz.scene", level=3)["content"]


def test_intro_script_and_both_guides_use_the_same_checked_recipe():
    example = runpy.run_path("examples/first_analysis.py")
    example["main"]()
    blocks = []
    for path in ("docs/first_measurement.md", "docs/first_measurement.zh-CN.md"):
        text = Path(path).read_text(encoding="utf-8")
        assert "examples/first_analysis.py" in text
        (block,) = [
            part.split("```")[0] for part in text.split("```python\n")[1:] if "inverted_cdf" in part.split("```")[0]
        ]
        blocks.append(block)
    assert blocks[0] == blocks[1]
    env = {"sim": example["sample"]()}
    exec(blocks[0], env)
    assert float(env["result"].value["mass"].in_units("Msol")) == 100
    assert float(env["result"].value["r50"].in_units("kpc")) == 1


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


def test_quick_start_is_one_standalone_example_in_both_languages(capsys):
    examples = []
    for name in ("README.md", "README.zh-CN.md"):
        text = Path(name).read_text(encoding="utf-8")
        assert text.count("\n## ") == 3
        assert "python -m pip install -e ." in text
        (block,) = [part.split("```")[0] for part in text.split("```python\n")[1:]]
        exec(block, {})
        assert capsys.readouterr().out.strip() == "[4.0, 5.0]"
        examples.append(block)
    assert examples[0] == examples[1]


def test_first_measurement_blocks_run_in_order_in_both_languages():
    examples = []
    for name in ("docs/first_measurement.md", "docs/first_measurement.zh-CN.md"):
        blocks = [text.split("```")[0] for text in Path(name).read_text(encoding="utf-8").split("```python\n")[1:]]
        scope = {}
        for block in blocks:
            exec(block, scope)
        assert float(scope["result"].value["mass"].in_units("Msol")) == 9
        assert float(scope["result"].value["r50"].in_units("kpc")) == 1.5
        assert scope["image"].data.shape == (1, 2)
        examples.append(blocks)
    assert examples[0] == examples[1]
