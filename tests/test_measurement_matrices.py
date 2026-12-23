"""Check the installed goal and input tree, including incomplete evidence and composition."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from pynbodyext import disclose

SUBJECTS = ("dynamics", "gas", "catalogues", "histories", "projection", "fields", "statistics")
FLOW = "measure/gas/flows"
PPV = "measure/projection/ppv"


def overview(path):
    return disclose(path, limit=100)["children"]


def families():
    return [row["path"] for name in SUBJECTS for row in overview("measure/" + name)]


def test_all_families_expose_compact_scientific_choices():
    assert len(families()) == len(set(families())) >= 68
    for path in families():
        family = disclose(path)
        matrix = family["matrix"]
        assert matrix in {row["path"] for row in family["children"]}
        response = disclose(matrix)
        assert response["kind"] == "matrix" and response["assessment"]["status"] == "choose"
        assert "content" not in response and "details" not in response
        assert {"compose", "derive", "calculator", "native"} <= set(response["references"])
        extension = disclose(matrix, section="Extension")
        assert extension["lang"] == "en"
        assert extension["entry"] == "docs/agent/matrices.md"
        assert "calculator" in extension["content"] and "native" in extension["content"]
        goals = overview(matrix)
        assert goals and len({g["goal"] for g in goals}) == len(goals)
        for goal in goals:
            assert goal["sources"]
            page = disclose(path, goal=goal["goal"], limit=100)
            assert page["path"] == goal["path"]
            assert page["assessment"]["status"] == "choose"
            assert [r["source"] for r in page["children"]] == goal["sources"]


@pytest.mark.parametrize("subject", SUBJECTS)
def test_each_cell_names_real_operations_and_requires_explicit_evidence(subject):
    actions = set()
    for family in overview("measure/" + subject):
        path = family["path"]
        covered = set()
        for goal in overview(disclose(path)["matrix"]):
            for source in overview(goal["path"]):
                key = source["path"]
                selection = disclose(key)
                page = disclose(key, level=2)
                route = page["details"]
                covered.add(disclose(route["entry"])["path"])
                args = {"goal": goal["goal"], "source": source["source"]}
                assert disclose(path, **args)["path"] == key
                assert route["goal"] == args["goal"] and route["source"] == args["source"]
                assert route["requires"] and route["checks"]
                assert "Scope" in disclose(key, level=3)["content"]
                assert page["assessment"]["status"] == "verify"
                assert "fields" in page["assessment"]["unknown"]
                assert page["lang"] == "en" and "how" not in route and "scope" not in route
                actions.add(route["action"])
                assert source["action"] == route["action"]
                if route["action"] == "compose":
                    assert route["via"] and "Composition" in disclose(key, level=4)["content"]
                else:
                    assert not route["via"]
                for name in [*route["via"], route["entry"]]:
                    api = disclose(name)
                    assert api["visibility"] in {"export", "member"}, (key, name)
                    assert api["path"] in {row["path"] for row in selection["children"]}
                assert {"Inputs", "Output", "Definition", "Composition", "Example"} <= set(selection["sections"])
                inputs = disclose(key, section="Inputs")
                assert inputs["lang"] == "en"
                assert all(name in inputs["content"] for name in route["requires"])
                assert all(text in inputs["content"] for text in route["checks"].values())
                assert disclose(key, section="Output")["content"]
                assert disclose(key, section="Example")["content"]
                assert disclose(key, section="Definition")["content"]
                required = route["requires"]
                confirmed = dict.fromkeys(route["checks"], True)
                assert disclose(key, fields=required, checks=confirmed)["assessment"]["status"] == "ready"
                for name in required:
                    remaining = [item for item in required if item != name]
                    missing = disclose(key, fields=remaining, checks=confirmed)["assessment"]
                    assert missing["status"] == "blocked" and missing["missing"] == [name]
                unknown = disclose(key, fields=required)["assessment"]
                assert unknown["status"] == "verify" and set(unknown["unknown"]) == set(confirmed)
                for name in confirmed:
                    bad = disclose(key, fields=required, checks={**confirmed, name: False})["assessment"]
                    assert bad["status"] == "blocked" and bad["failed"] == [name]
        operations = {
            row["path"]
            for row in overview(path)
            if row["kind"] == "api" and disclose(row["path"])["role"] not in {"record", "interface", "result"}
        }
        assert operations <= covered, path
    assert actions == {"measure", "compose"}


def test_missing_velocity_is_a_data_gap_and_not_an_extension_request():
    args = {"goal": "shell_flux", "source": "particles"}
    route = disclose(FLOW, level=2, **args)
    detail = route["details"]
    assert detail["entry"] == "pynbodyext.properties.RadialMassFlux"
    assert detail["action"] == "measure"
    assert {"pos", "mass", "vel", "rmin", "rmax"} <= set(detail["requires"])
    page = disclose(FLOW, **args, fields=[v for v in detail["requires"] if v != "vel"])
    assert page["assessment"]["missing"] == ["vel"]
    assert page["assessment"]["status"] == "blocked"
    assert "frame" in page["assessment"]["unknown"]
    assert "next" not in page and "content" not in page
    detail["requires"].clear()
    assert disclose(FLOW, **args, fields=[])["assessment"]["missing"]


def test_discovery_by_input_is_scoped_paginated_and_never_guesses_a_goal():
    filtered = disclose(PPV, source="particles", limit=1)
    assert filtered["assessment"]["status"] == "choose"
    assert filtered["total"] > 1 and filtered["next_offset"] == 1
    second = disclose(PPV, source="particles", offset=1, limit=1)
    assert filtered["children"] != second["children"]
    for row in disclose(PPV, source="particles", limit=100)["children"]:
        assert row["source"] == "particles" and disclose(row["path"], level=2)["details"]["source"] == "particles"
    absent = disclose(PPV, goal="spectrum", source="stellar_profile")
    assert absent["assessment"]["status"] == "blocked" and "details" not in absent
    assert "cube" in {row["source"] for row in absent["children"]}
    unknown = disclose(PPV, goal="unlisted_estimator")
    assert unknown["assessment"]["status"] == "unlisted" and "details" not in unknown
    assert "compose" in unknown["references"] and "next" not in unknown


def test_ppv_product_and_composition_lead_to_the_same_spectrum():
    import numpy as np
    import pynbody
    from pynbody.array import SimArray

    from pynbodyext import properties
    from pynbodyext.calculate import Bin1D

    direct = disclose(PPV, goal="spectrum", source="cube", level=2)["details"]
    plan = disclose(PPV, goal="spectrum", source="particles", level=2)["details"]
    assert direct["action"] == "measure" and plan["action"] == "compose"
    assert direct["entry"] == plan["entry"] == "pynbodyext.properties.ppv_spectrum"
    assert plan["via"] == ["pynbodyext.properties.PPVCube"]
    assert "vel" not in direct["requires"] and "vel" in plan["requires"]
    selected = {"goal": "spectrum", "source": "particles"}
    assert "velocity_edges" in disclose(PPV, section="Inputs", **selected)["content"]
    assert "result : mapping" in disclose(PPV, section="Parameters", **selected)["content"]
    gas = pynbody.new(gas=2)
    gas["pos"] = SimArray([[0.5, 0.5, 0.0], [1.5, 0.5, 0.0]], "kpc")
    gas["vel"] = SimArray([[0.0, 0.0, -1.0], [0.0, 0.0, 1.0]], "km s^-1")
    gas["mass"] = SimArray([2.0, 3.0], "Msol")
    sky = Bin1D("x", edges=[0, 1, 2]) @ Bin1D("y", edges=[0, 1])
    cube = properties.PPVCube(sky, [-2, 0, 2])(gas)
    np.testing.assert_allclose(properties.ppv_spectrum(cube), [2.0, 3.0])


def test_cancelled_kinetic_integral_can_still_have_a_defined_centroid():
    import numpy as np
    import pynbody
    from pynbody.array import SimArray

    from pynbodyext.calculate import Bin1D
    from pynbodyext.properties import GasAperture, GasProjection

    route = disclose("measure/projection/apertures", goal="signal", source="sz_particles", level=3)
    assert disclose(route["path"], level=2)["details"]["via"] == ["pynbodyext.properties.GasProjection"]
    gas = pynbody.new(gas=2)
    gas["pos"] = SimArray([[0.5, 0.5, 0.5], [1.5, 0.5, 0.5]], "kpc")
    gas["vel"] = SimArray([[0.0, 0.0, -10.0], [0.0, 0.0, 10.0]], "km s^-1")
    for name, unit in [("rho", "Msol kpc^-3"), ("mass", "Msol"), ("ne", "cm^-3"), ("temp", "K")]:
        gas[name] = SimArray([1.0, 1.0], unit)
    sky = Bin1D("x", edges=[0, 1, 2]) @ Bin1D("y", edges=[0, 1])
    signal = GasAperture(2, center=(1, 0.5), source=GasProjection(sky))(gas)["kinetic_sz"]
    np.testing.assert_allclose(signal["integral"], 0.0, atol=1e-15)
    np.testing.assert_allclose(signal["centroid"], [1.0, 0.5])
    assert "absolute" in route["content"]


def test_flux_path_also_accepts_custom_band_names():
    from pynbodyext.properties import XRayBands, xray_band_table

    table = xray_band_table(
        [1e6, 1e8], [0.5, 1.5, 2.5], [[1.0, 2.0], [3.0, 4.0]], bands={"lo": (0.5, 1.5), "hi": (1.5, 2.5)}
    )
    with pytest.raises(ValueError, match="hardness"):
        XRayBands(table)
    assert XRayBands(table, hardness=None).hardness is None
    route = disclose("measure/projection/observation", goal="flux", source="plasma", level=4)
    assert "XRayBands(table, hardness=None)" in route["content"]


def test_composed_bar_structure_does_not_require_velocities():
    from examples.stellar_bars import synthetic_disc
    from pynbodyext.calculate import Bin1D
    from pynbodyext.properties import BarStructure, FourierModes

    route = disclose("measure/dynamics/bars", goal="structure_plan", source="stars", level=2)["details"]
    assert "vel" not in route["requires"] and route["via"] == ["pynbodyext.properties.FourierModes"]
    rings = Bin1D("rxy", "0.5 kpc", "4.5 kpc", 4)
    plan = BarStructure(source=FourierModes(rings, modes=(2,), pattern_speed=False))
    bar = plan(synthetic_disc().star)
    assert bar["detected"] and float(bar["length"].in_units("kpc")) == pytest.approx(3.5)


def test_pilot_cells_are_shared_and_still_discriminate_rate_estimators():
    for goal in overview("measure/bars"):
        for source in overview(goal["path"]):
            key = source["path"]
            family = "bar_pattern_speed" if "/window/" in key else "bars"
            route = disclose("measure/dynamics/" + family, goal=goal["goal"], source=source["source"])
            assert route["path"] == key
    bad = disclose("measure/bars", goal="window", source="profile")
    assert bad["assessment"]["status"] == "blocked"
    assert [row["source"] for row in bad["children"]] == ["stars"]
    assert disclose("measure/bars/peak/profile", fields=["A2", "angle2"])["assessment"]["missing"] == ["pattern_speed2"]


@pytest.mark.parametrize(
    "args",
    [
        {"fields": "pos"},
        {"fields": [1]},
        {"fields": [""]},
        {"checks": {"frame": "true"}},
        {"checks": {"typo": True}},
        {"checks": []},
        {"goal": ""},
        {"source": 1},
        {"source": "stars", "query": "bar"},
        {"fields": [], "section": "Example"},
    ],
)
def test_invalid_evidence_cannot_be_treated_as_a_match(args):
    with pytest.raises(ValueError):
        disclose("measure/bars/window/stars", **args)


def test_no_checkout_or_scientific_imports_for_matrix_lookup(tmp_path):
    package = tmp_path / "pynbodyext"
    package.mkdir()
    for name in ("__init__.py", "log.py", "_disclosure.py", "_disclosure.json.gz"):
        shutil.copyfile(Path("pynbodyext") / name, package / name)
    code = """
import json, sys
from pynbodyext import disclose
r = disclose("measure/gas/flows", goal="shell_flux", source="particles", fields=["pos", "mass"])
assert "vel" in r["assessment"]["missing"]
assert not {"pynbody", "numpy", "sqlalchemy", "pynbodyext.properties"} & set(sys.modules)
print(json.dumps(r))
"""
    result = subprocess.check_output([sys.executable, "-S", "-c", code], cwd=tmp_path)
    assert json.loads(result)["lang"] == "en"


def test_bilingual_source_guidance_runs_on_the_english_catalogue():
    import re

    from scripts.disclosure_guides import guide_records

    guide = "docs/agent/matrices.md"
    variants = guide_records()[guide]
    examples = []
    for lang in ("en", "zh-CN"):
        blocks = []
        for title, text in variants[lang]["sections"].items():
            page = {"content": text}
            if lang == "en":
                page = disclose(guide, section=title)
                assert page["content"] == text and "next_start" not in page
            blocks.extend(re.findall(r"```python\n(.*?)```", page["content"], re.DOTALL))
        examples.append(blocks)
    assert examples[0] == examples[1] and len(examples[0]) == 3
    for block in examples[0]:
        exec(compile(block, guide, "exec"), {})
