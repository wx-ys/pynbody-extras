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
    assert name + ".run" in disclose(name, role="method", query="FourierModes.run", compact=True)
    assert disclose("pynbodyext.Database") == disclose("pynbodyext.database.Database")
    assert {"calculator/ImageClumps", "post/image.clumps"} <= disclose(query="ImageClumps").keys()
    assert disclose("pynbodyext.properties.surface_transport")["role"] == "function"
    assert disclose("api/pynbodyext.extensions.postprocessors.surface_transport")["role"] == "module"
    assert disclose("pynbodyext.calculate.Bin1D.execute")["summary"].endswith(".")


def test_member_search_respects_receiver_in_selected_branch():
    owner = "pynbodyext.properties.FourierModes"
    members = paths(disclose(owner))[0]
    for branch in (owner, members):
        assert disclose(branch, query="DehnenBar.run")["total"] == 0
        assert disclose(branch, query="FourierModes.run")["total"] == 1


def test_reference_lists_all_public_measurements_and_guides():
    from pynbodyext import properties

    assert set(disclose("pynbodyext.properties", compact=True)) == {
        "pynbodyext.properties." + name for name in properties.__all__
    }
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
    page = disclose("registry/derived", limit=3, include_hidden=True)
    registrations = json.loads(Path("docs/agent/registries.json").read_text(encoding="utf-8"))
    assert page["total"] == len(registrations["derived"]) >= 164 and page["next_offset"] == 3
    assert set(paths(page)).isdisjoint(paths(disclose("registry/derived", offset=3, include_hidden=True)))
    assert disclose(query="unavailable-no-data") == {}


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
assert disclose(query="Dehnen")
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
    assert catalog["schema_version"] == 3
    assert not any(n["kind"] in {"topic", "route", "matrix", "action"} for n in catalog["nodes"].values())
    pending = ["api", "guides", "examples", "registry"]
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


def test_tool_method_lookup_preserves_receiver_and_searches_api_aliases():
    receiver = "pynbodyext.properties.FourierModes"
    assert receiver + ".run" in disclose("calculator/FourierModes", role="method", compact=True)


def test_public_api_alias_is_searchable():
    assert disclose("api", query="pynbodyext.calculate.bins.Bin1D")["total"] >= 1
