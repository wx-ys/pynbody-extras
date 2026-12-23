"""Check curated routes and role-specific examples distributed through the installed catalogue."""

import csv
import doctest
import importlib
import inspect
import re
from pathlib import Path

import pytest

from pynbodyext import disclose

PUBLIC = Path("docs/agent/inventory.csv")
TOPICS = ["dynamics", "gas", "catalogues", "histories", "projection", "fields", "statistics"]
WORKFLOWS = [
    "compose/prepare",
    "compose/pipeline",
    "compose/bins",
    "compose/observe",
    "compose/replay",
    "derive",
    "calculator",
    "native",
]


def test_every_exported_class_and_function_has_an_authored_docstring():
    with PUBLIC.open(encoding="utf-8", newline="") as stream:
        missing = [
            r["definition"]
            for r in csv.DictReader(stream)
            if r["visibility"] == "export" and r["documentation"] == "missing"
        ]
    assert not missing


@pytest.mark.parametrize("subject", TOPICS)
def test_each_measurement_family_discloses_a_worked_entry(subject):
    path = "measure/" + subject
    children = disclose(path, limit=100)["children"]
    assert children
    for child in children:
        node = disclose(child["path"], limit=100, level=2)
        entry = node["details"]["entry"]
        api = disclose(entry)
        assert api["path"] in {item["path"] for item in node["children"]}
        details = node["details"]
        assert details["input_kind"] and details["requires"] and details["check"]
        for level, default_source in [
            ("Inputs", "Parameters"),
            ("Definition", "Notes"),
            ("Output", "Returns"),
            ("Composition", "See Also"),
            ("Example", "Examples"),
        ]:
            page = disclose(child["path"], section=level)
            if level == "Inputs" and "Parameters" not in api["sections"]:
                assert page["content"] == ", ".join(details["requires"])
                continue
            source = "Yields" if level == "Output" and "Returns" not in api["sections"] else default_source
            assert page["content"] and page["content"] == disclose(entry, section=source)["content"]
            assert page["lang"] == "en"
            assert (page["entry"], page["source_section"]) == (entry, source)
        assert ">>>" in disclose(child["path"], section="Example")["content"]


def test_reading_a_definition_in_parts_preserves_the_method_and_source():
    path = "measure/gas/flows"
    result = disclose(path, level=2)
    assert "content" not in disclose(path)
    assert result["details"]["entry"] == "pynbodyext.properties.RadialMassFlux"
    parts = []
    offset = 0
    while True:
        page = disclose(path, section="Definition", max_chars=61, start=offset)
        assert page["entry"] == result["details"]["entry"]
        assert page["source_section"] == "Notes" and page["lang"] == "en"
        parts.append(page["content"])
        if "next_start" not in page:
            break
        assert offset < page["next_start"]
        offset = page["next_start"]
    assert len(parts) > 1
    assert "".join(parts) == disclose(page["entry"], section="Notes", max_chars=16000)["content"]


@pytest.mark.parametrize("path", WORKFLOWS)
def test_action_branches_link_their_contracts(path):
    node = disclose(path, level=2)
    # Action nodes already have the independent stellar-disc example.
    extra = "Example" if path.startswith("compose/") else "Worked example"
    assert "Example" in node["sections"] and ">>>" in disclose(path, section=extra)["content"]
    entry = disclose(node["details"]["entry"])
    assert entry["visibility"] == "export"
    assert entry["path"] in [item["path"] for item in node["children"]] + node.get("references", [])


def test_index_preserves_bars_and_all_subjects():
    assert disclose("measure/bars/peak/profile", level=2)["details"]["requires"] == ["A2", "angle2", "pattern_speed2"]
    branches = [item["path"] for topic in TOPICS for item in disclose("measure/" + topic, limit=None)["children"]]
    assert len(set(branches)) == len(branches) >= 68


EXAMPLES = {
    "calculate": "Gini M20 Noise PSF Smooth Fit FitResult MapJob CurveJob ProfilePlan Bin2D Bin3D Pipeline PropertyBase PostprocessorBase",
    "properties": "spin_angle_deg epicyclic_frequency conditional_distribution covering_fraction jeans_scales Camera project_grid",
    "calculate.params": "resolve_value_for",
    "calculate.result.reports": "summary perf_table pipeline_report",
    "filters": "Annulus BandPass Cuboid Disc Ellipsoid FamilyFilter HighPass LowPass SolarNeighborhood Sphere",
    "transforms": "AlignVec ShiftPosTo ShiftVelTo WrapBox",
    "util.arrays": "get_array has_array",
    "sql": "SQLiteBackend PostgreSQLBackend",
    "database": "Database",
    "viz": "color_limits",
    "imaging.image.morphology": "gini m20",
    "plot.merger_tree": "layout_merger_tree",
    "gravity": "calculate_potential calculate_acceleration",
}


@pytest.mark.parametrize("module,name", [(m, n) for m, names in EXAMPLES.items() for n in names.split()])
def test_supporting_examples_run_without_checkout_files(module, name):
    if module == "gravity":
        from native_helpers import require_native

        require_native()
    obj = getattr(importlib.import_module("pynbodyext." + module), name)
    doc = inspect.cleandoc(obj.__doc__ or "")
    assert "Examples\n--------" in doc and "See Also\n--------" in doc
    assert doc.partition("\n")[0].endswith(".")
    if "Parameters\n----------" in doc and module == "properties":
        section = doc.partition("Parameters\n----------")[2].partition("\nReturns\n")[0]
        given = {n for group in re.findall(r"^(\w+(?:, \w+)*) : .+", section, re.MULTILINE) for n in group.split(", ")}
        assert given == set(inspect.signature(obj).parameters)
    parts = doc.rsplit("Examples\n--------", 1)
    test = doctest.DocTestParser().get_doctest(parts[1], {}, name, inspect.getfile(obj), 0)
    assert test.examples
    result = doctest.DocTestRunner().run(test)
    assert result.failed == 0 and result.attempted == len(test.examples)


@pytest.fixture(scope="module")
def workflows():
    from scripts.disclosure_guides import guide_records

    return guide_records()["docs/agent/workflows.md"]


@pytest.mark.parametrize("subject", TOPICS)
def test_subject_workflows_are_standalone_and_bilingual(subject, workflows):
    page = disclose("measure/" + subject, section="Workflow")
    assert page["lang"] == "en" and "next_start" not in page
    assert page["content"] == workflows["en"]["sections"][subject]
    examples = []
    for lang in ("en", "zh-CN"):
        (code,) = re.findall(r"```python\n(.*?)```", workflows[lang]["sections"][subject], re.DOTALL)
        examples.append(code)
    assert examples[0] == examples[1] and "assert " in examples[0]
    exec(compile(examples[0], subject, "exec"), {})
