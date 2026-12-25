"""Exercise the public information interface without running a scientific calculation."""

import gzip
import json
import subprocess
import sys
from pathlib import Path

import pytest

from pynbodyext import disclose


def paths(result):
    return [item["path"] for item in result["children"]]


def test_five_actions_are_compact_and_conditional():
    root = disclose()
    actions = ["measure", "compose", "derive", "calculator", "native"]
    assert paths(root) == actions
    assert len(json.dumps(root, ensure_ascii=False)) < 1300
    assert "dedicated" in root["children"][0]["title"]
    assert "measured bottleneck" in root["children"][-1]["title"]
    for index, action in enumerate(actions):
        node = disclose(action)
        assert node.get("next") == (actions[index + 1] if index < 4 else None)
        assert node["children"] and "content" not in node
        assert "Example" in node["sections"]
        assert "python" in disclose(action, section="Example")["content"]
    assert "performance" in disclose("calculator")["advance_when"]
    assert "measure/bars" in paths(disclose("measure"))
    assert "registry/derived" in paths(disclose("derive"))


def test_input_requirements_stay_attached_to_the_correct_estimator():
    assert paths(disclose(query="stellar bar"))[0] == "measure/bars"
    assert paths(disclose(query="bar", limit=1)) == ["measure/bars"]
    assert paths(disclose(query="gas", limit=1)) == ["measure/gas"]
    assert "docs/gas_dynamics.md" in paths(disclose(query="gas dynamics"))
    assert paths(disclose(query="pattern speed"))[0] == "measure/bars"
    assert paths(disclose("measure/bars/window")) == ["measure/bars/window/stars"]
    for source in ("profile", "grid", "stars", "modes"):
        node = disclose("measure/bars/peak/" + source, level=2)
        route = node["details"]
        assert "detected" in route["check"]
        assert route["geometry"] == "rxy"
        assert "centred" in route["required_frame"] and "frame" not in route
        assert disclose(route["entry"])["kind"] == "api"
        if source == "modes":
            assert route["required_mode"] == 2
        if source in ("profile", "grid"):
            assert route["requires"] == ["A2", "angle2", "pattern_speed2"]
    assert "vel" in disclose("measure/bars/window/stars", level=2)["details"]["requires"]
    assert "vel" not in disclose("measure/bars/shape/stars", level=2)["details"]["requires"]
    assert "PatternSpeed" in disclose("measure/bars/inertia/stars", level=2)["details"]["entry"]


def test_aliases_inheritance_disambiguation_and_missing_text():
    name = "pynbodyext.properties.FourierModes"
    summary = disclose(name)
    assert summary["lang"] == "en" and summary["role"] == "measurement"
    assert disclose(name, level=2)["signature"].startswith("(bins, *") and "content" not in summary
    assert "exp(-i m phi)" in disclose(name, section="Notes")["content"]
    assert ">>>" in disclose(name, section="Examples")["content"]
    assert disclose(name + ".run", level=2)["signature"].startswith("(sim, ")
    assert disclose(name + ".run")["title"] == name + ".run"
    assert len(summary["children"]) == 1
    members = disclose(paths(summary)[0], limit=100)
    assert name + ".run" in paths(members)
    assert paths(disclose(query=name + ".run"))[0] == disclose(name + ".run")["path"]
    assert disclose(name + ".run")["path"] in paths(disclose(query="FourierModes.run"))
    assert disclose("pynbodyext.Database") == disclose("pynbodyext.database.Database")
    hits = paths(disclose(query="ImageClumps"))
    assert {disclose("pynbodyext." + pkg + ".ImageClumps")["path"] for pkg in ("calculate", "properties")} <= set(hits)
    assert disclose("pynbodyext.properties.surface_transport")["role"] == "function"
    assert disclose("api/pynbodyext.extensions.postprocessors.surface_transport")["role"] == "module"
    assert disclose("pynbodyext.calculate.Bin1D.execute")["summary"].endswith(".")


def test_member_search_respects_receiver_in_selected_branch():
    owner = "pynbodyext.properties.FourierModes"
    members = paths(disclose(owner))[0]
    for branch in ("measure/gas", owner, members):
        assert disclose(branch, query="DehnenBar.run")["total"] == 0
    for branch in ("measure/dynamics", owner, members):
        assert disclose(branch, query="FourierModes.run")["total"] == 1


def test_subjects_cover_all_properties_and_find_related_guides():
    from pynbodyext import properties

    properties_in_tree = set()
    for subject in paths(disclose("measure")):
        if subject.startswith("measure/") and subject != "measure/bars":
            for task in paths(disclose(subject, limit=100)):
                if task.startswith(subject + "/"):
                    properties_in_tree.update(paths(disclose(task)))
    assert {disclose("pynbodyext.properties." + name)["path"] for name in properties.__all__} <= properties_in_tree
    assert "docs/gas_dynamics.md" in disclose("measure/gas")["references"]
    assert "docs/agent/bars.md" in disclose("measure/dynamics")["references"]
    assert "compose/replay" in paths(disclose("compose"))
    assert "pynbodyext/calculate/store/README.md" in paths(disclose("compose/replay"))
    assert "docs/agent/bars.md" in paths(disclose("guides", query="stellar bar"))


def test_english_guides_registry_and_pagination_are_repeatable():
    guide = "docs/fields_and_dynamics.md"
    section = "Fourier modes and bar structure"
    assert section in disclose(guide)["sections"]
    assert "C_m" in disclose(guide, section=section)["content"]
    assert disclose("pynbodyext/database/REFERENCE.md")["lang"] == "en"
    path = "examples/stellar_bars.py"
    content = ""
    while True:
        chunk = disclose(path, section="Source", start=len(content), max_chars=530)
        assert 0 < len(chunk["content"]) <= 530
        content += chunk["content"]
        if "next_start" not in chunk:
            break
        assert chunk["next_start"] == len(content)
    assert content == Path(path).read_text(encoding="utf-8")
    saved = disclose("registry/derived/A2", level=2)
    saved["details"]["particles"].clear()
    assert disclose("registry/derived/A2", level=2)["details"]["particles"] == ["pos", "mass"]
    page = disclose("registry/derived", limit=3)
    registrations = json.loads(Path("docs/agent/registries.json").read_text(encoding="utf-8"))
    assert page["total"] == len(registrations["derived"]) >= 164 and page["next_offset"] == 3
    assert set(paths(page)).isdisjoint(paths(disclose("registry/derived", offset=3)))
    assert disclose(query="unavailable-no-data")["total"] == 0


def test_invalid_requests_cannot_trigger_imports_or_read_paths():
    for path in ("../../setup.py", "os.system", "ImageClumps", "measure/bars/window/grid"):
        with pytest.raises(KeyError):
            disclose(path)
    with pytest.raises(KeyError):
        disclose("compose", section="nonexistent")
    for options in (
        {"limit": 0},
        {"limit": 2.5},
        {"start": True},
        {"offset": -1},
        {"max_chars": 0},
        {"start": -1},
        {"lang": "unknown"},
        {"query": " "},
        {"query": "bar", "section": "Notes"},
    ):
        with pytest.raises(ValueError):
            disclose(**options)


def test_offline_without_checkout_or_site_packages(tmp_path):
    # Only ship the package root helpers and resource, with no docs, scripts or scientific modules.
    import shutil

    target = tmp_path / "pynbodyext"
    target.mkdir()
    for name in ("__init__.py", "log.py", "_disclosure.py", "_disclosure.json.gz"):
        shutil.copyfile(Path("pynbodyext") / name, target / name)
    subprocess.run(
        [
            sys.executable,
            "-S",
            "-c",
            """
import sys
import pynbodyext
assert "pynbodyext._disclosure" not in sys.modules
from pynbodyext import disclose
assert "pynbodyext.calculate" not in sys.modules
assert "gzip" not in sys.modules
assert disclose(query="Dehnen")["total"]
assert disclose("pynbodyext.properties.DehnenBar", section="Notes")["content"]
assert disclose("docs/agent/bars.md")["sections"]
assert not {"numpy", "pynbody", "sqlalchemy", "pynbodyext.properties"} & set(sys.modules)
""",
        ],
        cwd=tmp_path,
        check=True,
    )


def test_packaged_catalog_matches_sources_and_every_node_is_reachable():
    from scripts.build_disclosure import build

    catalog = build()
    assert json.loads(gzip.decompress(Path("pynbodyext/_disclosure.json.gz").read_bytes())) == catalog
    assert not any("zh-CN" in item for item in catalog["nodes"].values())
    pending = [""]
    visited = set()
    while pending:
        key = pending.pop()
        if key in visited:
            continue
        visited.add(key)
        node = catalog["nodes"][key]
        pending.extend(node.get("children", ()))
        pending.extend(node.get("references", ()))
    assert visited == set(catalog["nodes"])
