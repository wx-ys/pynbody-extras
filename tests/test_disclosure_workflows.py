"""Check scientific tutorials and role-specific examples distributed through the installed catalogue."""

import csv
import doctest
import importlib
import inspect
import re
from pathlib import Path

import pytest

from pynbodyext import disclose

PUBLIC = Path("docs/agent/inventory.csv")
WORKFLOWS = re.findall(r"^## (.+)$", Path("docs/agent/workflows.md").read_text(encoding="utf-8"), re.MULTILINE)


def test_every_exported_class_and_function_has_an_authored_docstring():
    with PUBLIC.open(encoding="utf-8", newline="") as stream:
        missing = [
            r["definition"]
            for r in csv.DictReader(stream)
            if r["visibility"] == "export" and r["documentation"] == "missing"
        ]
    assert not missing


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


@pytest.mark.parametrize("subject", WORKFLOWS)
def test_subject_workflows_are_standalone_and_bilingual(subject, workflows):
    page = disclose("docs/agent/workflows.md", section=subject, max_chars=16000)
    assert page["lang"] == "en" and "next_start" not in page
    assert page["content"] == workflows["en"]["sections"][subject]
    examples = []
    for lang in ("en", "zh-CN"):
        (code,) = re.findall(r"```python\n(.*?)```", workflows[lang]["sections"][subject], re.DOTALL)
        examples.append(code)
    assert examples[0] == examples[1] and "assert " in examples[0]
    exec(compile(examples[0], subject, "exec"), {})
