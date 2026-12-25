"""Exercise the English selection and drill-down contract on the installed reader."""

import csv
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from pynbodyext import disclose

FLOW = "measure/gas/flows"
NAME = "pynbodyext.properties.RadialMassFlux"
ROUTE = FLOW + "/matrix/shell_flux/particles"


def test_start_with_summaries_and_defer_every_contract():
    assert "L1" in disclose()["hint"]
    assert disclose(NAME) == disclose(NAME, level=1) == disclose(NAME, level="summary")
    names = disclose(FLOW, level="L0")
    entries = disclose(FLOW)
    assert entries["level"] == "L1"
    for a, b in zip(names["children"], entries["children"], strict=True):
        assert a["path"] == b["path"] and "summary" not in a
        if b["kind"] == "api":
            assert b["summary"] == disclose(b["title"])["summary"]
    for row in (disclose(NAME), disclose(ROUTE), entries, *entries["children"]):
        assert not {"signature", "content", "details", "checks", "requires", "assessment"} & row.keys()
    assert "summary" not in disclose(NAME, level=0)
    assert "summary" in disclose(NAME)
    assert "signature" in disclose(NAME, level="contract")


def test_classification_and_compact_dictionary():
    table = disclose(FLOW, compact=True, limit=None)
    assert len(table) >= 4
    assert table[NAME] == disclose(NAME)["summary"]
    assert set(table) <= disclose("measure/gas", compact=True, limit=None).keys()
    posts = disclose(FLOW, role="postprocessor", compact=True, limit=None)
    assert posts["pynbodyext.properties.MassLoading"] == disclose("pynbodyext.properties.MassLoading")["summary"]
    assert all(disclose(key)["role"] == "postprocessor" for key in posts)
    from pynbodyext import properties

    assert len(disclose("pynbodyext.properties", compact=True, limit=None)) == len(properties.__all__)
    with Path("docs/agent/inventory.csv").open(encoding="utf8") as stream:
        rows = list(csv.DictReader(stream))
    public = [r for r in rows if r["visibility"] == "export" and r["role"] not in {"module", "value", "type-alias"}]
    members = [r for r in rows if r["visibility"] == "member"]
    functions = sum(r["role"] == "function" for r in public)
    assert disclose("api", role="function")["total"] == functions >= 261
    assert disclose(role="class")["total"] == len(public) - functions >= 414
    assert disclose("api")["total"] == len(public)
    assert disclose("api", role="member")["total"] == len(members)
    for role, minimum in [("method", 1414), ("property", 325)]:
        assert disclose("api", role=role)["total"] == sum(r["role"] == role for r in members) >= minimum
    assert disclose("api", role="all")["total"] == len(members) + len(public)
    assert NAME in disclose("measure/gas", query="RadialMassFlux", role="measurement", compact=True)
    listing = disclose("measure/gas", listing=True, limit=2)
    assert len(listing["children"]) == listing["next_offset"] == 2
    assert all(x["summary"] and x["kind"] == "api" for x in listing["children"])
    data = disclose("api", level="names", compact=True, limit=3)
    assert list(data) == list(disclose("api", compact=True, limit=3))
    assert set(data.values()) <= {disclose(name)["role"] for name in data}


def test_full_summary_inventory_is_lossless_and_paginated():
    with Path("docs/agent/inventory.csv").open(encoding="utf8") as f:
        rows = [
            row
            for row in csv.DictReader(f)
            if row["visibility"] == "member"
            or row["visibility"] == "export"
            and row["role"] not in {"module", "value", "type-alias"}
        ]
    table = disclose("api", role="all", compact=True, limit=None)
    assert len(rows) == len(table)
    assert all(row["summary"].strip() for row in rows)
    assert all(s.endswith(".") and not re.search(r"\. [A-Z]", s) for s in table.values())
    assert {disclose(name)["path"] for name in table} == {"api/" + row["definition"] for row in rows}
    assert all(disclose(name)["summary"] == value for name, value in table.items())
    missing_contracts = [name for name in table if "unavailable" in disclose(name, level=2)]
    assert not missing_contracts
    first = disclose("api", role="all", limit=10, compact=True)
    second = disclose("api", role="all", offset=10, limit=10, compact=True)
    assert list(first) + list(second) == list(table)[:20]
    methods = disclose("pynbodyext.properties.FourierModes", role="method", compact=True, limit=None)
    assert "pynbodyext.properties.FourierModes.run" in methods
    assert not any("DehnenBar" in name for name in methods)


def test_levels_are_independent_bounded_and_preserve_implementation_owners():
    sections = {
        2: ("contract", "Parameters"),
        3: ("science", "Notes"),
        4: ("examples", "Examples"),
        5: ("implementation", "Implementation"),
    }
    for code, (level, heading) in sections.items():
        page = disclose(NAME, level=code, max_chars=16000)
        assert page == disclose(NAME, level=level, max_chars=16000)
        assert heading in page["content"] and page["level"] == f"L{code}"
        if code != 4:
            assert ">>>" not in page["content"]
        pieces = []
        start = 0
        while True:
            part = disclose(NAME, level=code, max_chars=65, start=start)
            assert 0 < len(part["content"]) <= 65
            pieces.append(part["content"])
            if "next_start" not in part:
                break
            start = part["next_start"]
        assert "".join(pieces) == page["content"]
    assert "Returns" in disclose(NAME, level=2)["content"]
    assert (
        "declared_dependencies"
        in disclose("pynbodyext.properties.FourierModes.declared_dependencies", level=5)["content"]
    )
    assert "Yields" in disclose("pynbodyext.properties.iter_hdf5_particles", level=2)["content"]
    assert "PPVCube" in disclose("measure/projection/ppv", goal="spectrum", source="particles", level=4)["content"]
    assert disclose(ROUTE, fields=[])["assessment"]["status"] == "blocked"


@pytest.mark.parametrize(
    "bad",
    [
        {"level": True},
        {"level": -1},
        {"level": 6},
        {"level": "all"},
        {"role": "unlisted_role"},
        {"compact": True, "level": 3},
        {"level": 2, "section": "Example"},
        {"lang": "zh-CN"},
        {"level": "L0", "fields": []},
        {"routes": True, "query": "flow", "compact": True},
        {"listing": "yes"},
    ],
)
def test_incompatible_requests_fail_clearly(bad):
    with pytest.raises(ValueError):
        disclose(**bad)


def test_compact_registry_keeps_all_registration_keys():
    entries = disclose("registry", compact=True, limit=None)
    inventory = json.loads(Path("docs/agent/registries.json").read_text(encoding="utf-8"))
    assert set(entries) == {
        f"registry/{group}/{name}"
        for group, values in inventory.items()
        if isinstance(values, dict) and group != "counts"
        for name in values
    }
    # ADR-068 retired the original generic BoundPost volume conversion.
    assert "registry/posts/value.as_volume" not in entries
    assert "registry/posts/value.volume_plan" in entries
    assert len(entries) >= 238
    assert entries["registry/derived/A2"] == disclose("registry/derived/A2")["summary"]
    assert all(disclose(k)["summary"] == s for k, s in entries.items())
    assert disclose("registry/derived", compact=True, level=0, limit=1) == {"registry/derived/A1": "registration"}
    page = disclose("registry/posts", listing=True, query="smooth")
    assert any(row["path"] == "registry/posts/image.smooth" for row in page["children"])


def test_every_tool_role_links_to_extension_guidance():
    guide = "docs/agent/implementation.md"
    roles = disclose("api", role="all", compact=True, level=0, limit=None)
    for role in set(roles.values()):
        name = next(key for key, value in roles.items() if value == role)
        advice = disclose(guide, section=role)["content"]
        item = disclose(name, level=5, max_chars=16000)
        assert guide in item["references"] and item["implementation"]
        assert advice and advice in item["content"]


def test_drill_down_avoids_repeating_navigation_and_exposes_fixed_window():
    path = "measure/bars/window/stars"
    assert disclose(path, section="parameters") == disclose(path, section="Parameters")
    assert "region=(" in disclose(path, level=4)["content"]
    for level in (2, 3, 4, 5):
        result = disclose(path, level=level)
        assert not {"title", "children", "sections"} & result.keys()
    for path in ("calculator", "native", "derive"):
        assert "children" not in disclose(path, level=4)
    native = disclose("native", level=2)
    assert "performance target" in native["details"]["requires"]
    assert "softening" not in str(native)
    assert "signature" not in native


def test_contract_reports_member_annotations_and_registry_implementation():
    edges = disclose("pynbodyext.calculate.bins.archive.SavedBins.edges", level=2)
    assert edges["annotations"]["return"] == "np.ndarray"
    assert "unavailable" not in edges
    member = "pynbodyext.calculate.Bin1D.execute"
    assert "annotations" not in disclose(member)
    assert disclose(member, level=2)["annotations"]["return"] == "BinNDResult"
    route = "registry/posts/profile.bar"
    assert "pattern_speed" in disclose(route, level=3)["content"]
    assert "PeakBar" in disclose(route, level=4)["content"]
    assert disclose(route, level=5)["implementation"].endswith("PeakBar")
    derived = disclose("registry/derived/A2", level=5)
    assert derived["module"] == "pynbodyext.extensions.bin_derived.radial" and "derive" in derived["references"]


def test_standard_library_only():
    script = """
import sys
from pynbodyext import disclose
assert len(disclose("api", compact=True, limit=None)) == disclose("api")["total"] >= 675
assert disclose("pynbodyext.properties.DehnenBar", level="science")["content"]
assert not {"numpy","pynbody","pynbodyext.calculate","sqlalchemy"} & set(sys.modules)
"""
    subprocess.run([sys.executable, "-S", "-c", script], check=True)
