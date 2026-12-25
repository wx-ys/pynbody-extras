"""Check the generated API evidence and the offline stellar-bar decision path."""

import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
GUIDES = ROOT / "docs/agent"


def run(script, *args):
    return subprocess.run(
        [sys.executable, "-X", "utf8", f"scripts/{script}.py", *args],
        cwd=ROOT,
        check=True,
        capture_output=True,
        encoding="utf-8",
    ).stdout


def test_audit_is_current():
    run("audit_api", "--check")


def test_exports_aliases_members_and_callable_roles():
    from pynbodyext import calculate, properties, viz

    with (GUIDES / "inventory.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    exports = {path: row for row in rows for path in row["exports"].split()}
    for package in (properties, calculate, viz):
        assert {key.rpartition(".")[2] for key in exports if key.rpartition(".")[0] == package.__name__} == set(
            package.__all__
        )
    assert exports["pynbodyext.Database"] is exports["pynbodyext.database.Database"]
    assert exports["pynbodyext.StudyTable"]["role"] != "function"
    assert exports["pynbodyext.properties.Camera"] is exports["pynbodyext.viz.Camera"]
    assert exports["pynbodyext.calculate.ImageClumps"] is not exports["pynbodyext.properties.ImageClumps"]
    assert exports["pynbodyext.properties.DehnenResult"]["role"] == "result"
    assert "pattern_speed_error" in exports["pynbodyext.properties.DehnenResult"]["attributes"].split()
    assert exports["pynbodyext.properties.FourierModes"]["role"] == "measurement"
    assert "source" in exports["pynbodyext.properties.BarStructure"]["parameters"]
    assert exports["pynbodyext.properties.bar_structure"]["definition"].endswith(".kernels.bars.bar_structure")
    definitions = {r["definition"]: r for r in rows}
    assert len(definitions) == len(rows)
    assert definitions["pynbodyext.calculate.bins.profiles.GridProfiles.bar"]["role"] == "method"
    assert "pynbodyext.extensions.properties.generic.PatternSpeed" in definitions
    assert "pynbodyext.extensions.properties.generic.PatternSpeed" in exports
    assert "pynbodyext.properties.generic.PatternSpeed" not in exports
    assert exports["pynbodyext.properties.DehnenResult"]["definition"] == (
        "pynbodyext.extensions.properties.bar_pattern_speed.DehnenResult"
    )
    assert "pynbodyext.calculate.nodes.mixins._CalculatorRunMixin.__call__" in definitions
    assert "pynbodyext.calculate.bins.result.BinNDResult.__getitem__" in definitions
    assert "pynbodyext.calculate.bins.result.BinNDResult.derived" in definitions
    assert definitions["pynbodyext.calculate.bins.arrays.BinsArray.image"]["role"] == "property"
    assert definitions["pynbodyext._mypy_plugin"]["visibility"] == "private"
    assert {r["definition"] for r in rows if r["role"] == "module"} == {
        ".".join(p.relative_to(ROOT).with_suffix("").parts).removesuffix(".__init__")
        for p in (ROOT / "pynbodyext").rglob("*.py")
    }


def test_bar_disclosure_is_offline_and_section_bounded():
    args = ["--goal", "peak", "--source", "grid", "--fields", "A2,angle2,pattern_speed2", "--geometry", "rxy"]
    decision = json.loads(run("bar_discovery", *args))
    assert decision["status"] == "verify"
    assert "frame" in decision["unknown"]
    assert "doc" not in decision
    detail = json.loads(run("bar_discovery", *args, "--frame", "confirmed", "--section", "example"))
    assert detail["status"] == "ready"
    assert "pattern_speed=True" in detail["doc"]
    assert "Parameters\n---" not in detail["doc"]


@pytest.mark.parametrize(
    ("goal", "source", "fields", "status", "missing"),
    [
        ("speed", "stars", "pos,mass,vel", "choose", None),
        ("shape", "stars", "pos,mass", "ready", None),
        ("peak", "stars", "pos,mass", "blocked", "vel"),
        ("window", "grid", "A2,angle2,pattern_speed2", "blocked", "stars"),
        ("window", "stars", "pos,mass,vel", "ready", None),
        ("peak", "grid", "A2,angle2", "blocked", "pattern_speed2"),
        ("peak", "profile", "A2,angle2,pattern_speed2", "ready", None),
        ("shape", "grid", "A2", "blocked", "angle2"),
        ("peak", "modes", "modes,r_min,r_max,amplitude,angle,pattern_speed", "ready", None),
        ("inertia", "stars", "pos,mass,vel", "ready", None),
    ],
)
def test_bar_routes(goal, source, fields, status, missing):
    from scripts.bar_discovery import select

    result = select(goal, source, fields.split(","), frame="confirmed", geometry="rxy", mode2="confirmed")
    assert result["status"] == status
    if missing:
        assert missing in result["missing"]
        assert "call" not in result


def test_missing_evidence_is_not_confirmation():
    from scripts.bar_discovery import select

    assert (
        select("peak", "grid", ["A2", "angle2", "pattern_speed2"], frame="confirmed", geometry="r")["status"]
        == "blocked"
    )
    assert (
        select("shape", "modes", ["modes", "r_min", "r_max", "angle", "amplitude"], frame="confirmed")["status"]
        == "verify"
    )
    assert select("shape", "stars", None, frame="confirmed")["status"] == "verify"
    assert select("shape", "stars", [], frame="confirmed")["status"] == "blocked"
    assert (
        select(
            "shape",
            "modes",
            ["modes", "r_min", "r_max", "angle", "amplitude"],
            frame="confirmed",
            mode2="confirmed",
            geometry="r",
        )["status"]
        == "blocked"
    )


def test_returned_examples_use_live_or_detached_inputs():
    from examples.stellar_bars import measure, synthetic_disc
    from scripts.bar_discovery import CATALOG, describe, required_fields, select

    for goal in CATALOG["goals"]:
        sim = synthetic_disc()
        if goal == "shape":
            del sim["vel"]
        measured = measure(sim, pattern_speed=goal != "shape")
        grid = measured["columns"]
        inputs = {
            "stars": {"sim": sim},
            "grid": {"grid": grid},
            "modes": {"data": measured["modes"]},
            "profile": {"profile": grid.profile.select(*grid.keys())},
        }
        for source, goals in CATALOG["sources"].items():
            if goal not in goals:
                continue
            options = select(
                goal, source, required_fields(goal, source), frame="confirmed", geometry="rxy", mode2="confirmed"
            )
            env = dict(inputs[source])
            exec(describe(options, "example")["doc"], env)
            value = env["result"]
            if goal == "shape":
                assert "speed" not in options["check"] and value["detected"]
            elif goal == "peak":
                assert value["detected"]
                assert float(value["pattern_speed" if source == "modes" else "peak_pattern_speed"]) == pytest.approx(30)
            elif goal == "window":
                assert not value.detected and value.reason == "too_few_particles"
            else:
                assert float(value) == pytest.approx(float(measured["inertia"]))


def test_all_bar_routes_resolve_and_require_the_right_evidence():
    from scripts.bar_discovery import CATALOG, describe, required_fields, select

    for source, goals in CATALOG["sources"].items():
        for goal in goals:
            fields = required_fields(goal, source)
            result = select(goal, source, fields, frame="confirmed", geometry="rxy", mode2="confirmed")
            assert result["status"] == "ready"
            assert "Notes" in describe(result, "science")["doc"]
            assert "Returns" in describe(result, "call")["doc"]
            assert result["call"] in describe(result, "example")["doc"]
            for lang in ("bars.md", "bars.zh-CN.md"):
                assert f'id="{result["guide"].split("#")[1]}"' in (GUIDES / lang).read_text(encoding="utf-8")
            for field in fields:
                missing = select(
                    goal, source, set(fields) - {field}, frame="confirmed", geometry="rxy", mode2="confirmed"
                )
                assert missing["status"] == "blocked"
                assert field in missing["missing"]
                assert "doc" not in describe(missing, "example")


def test_disclosure_without_site_packages():
    code = subprocess.check_output(
        [
            sys.executable,
            "-S",
            "scripts/bar_discovery.py",
            "--goal",
            "inertia",
            "--source",
            "stars",
            "--fields",
            "pos,vel,mass",
            "--frame",
            "confirmed",
            "--section",
            "science",
        ],
        cwd=ROOT,
        encoding="utf-8",
    )
    assert "Notes" in json.loads(code)["doc"]


def test_known_entry_allows_reading_one_section_without_data():
    from scripts.bar_discovery import ENTRIES

    assert len(ENTRIES) == 10
    for entry in ENTRIES:
        info = json.loads(run("bar_discovery", "--entry", entry, "--section", "science"))
        assert "Notes" in info["doc"] and "Examples" not in info["doc"]
        assert "call" not in info and "status" not in info
    info = json.loads(run("bar_discovery", "--entry", "pynbodyext.properties.DehnenResult", "--section", "call"))
    assert "pattern_speed_error" in info["doc"]["Attributes"]


def test_agent_guide_pairs_and_links():
    import re

    for name in ("README", "bars", "audit", "docstrings", "../adr/0059-progressive-disclosure"):
        for suffix, other in ((".md", ".zh-CN.md"), (".zh-CN.md", ".md")):
            path = GUIDES / (name + suffix)
            content = path.read_text(encoding="utf-8")
            assert f"]({Path(name).name}{other})" in content
            for link in re.findall(r"\]\(([^)#\s]+)", content):
                if "://" not in link:
                    assert (path.parent / link).exists(), (path, link)
