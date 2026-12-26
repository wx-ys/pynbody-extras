"""Check the generated API evidence and the offline stellar-bar decision path."""

import csv
import subprocess
import sys
from pathlib import Path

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


def _check_member_lookup(enum):
    from scripts.audit_api import parameters
    from scripts.disclosure_api import _signature

    member = next(iter(enum))
    assert enum(member.value) is enum(value=member.value) is member
    names = parameters(enum)
    assert names == "value"
    assert _signature(enum, False, names) == ("(value)", ["value"])


def test_enum_inventory_and_disclosure_describe_member_lookup():
    from pynbodyext.calculate import CachePolicy

    _check_member_lookup(CachePolicy)


def test_native_kernel_inventory_and_disclosure_describe_member_lookup():
    from pynbodyext.gravity import KernelKind

    _check_member_lookup(KernelKind)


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
        "pynbodyext.extensions.properties._dehnen_result.DehnenResult"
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


def test_installed_bar_inputs_distinguish_shape_from_speed():
    from pynbodyext import disclose

    bar = disclose("post/profile.bar", level=2)["details"]
    assert bar["requires"] == ["A2", "angle2"]
    assert bar["conditional_requires"] == {"pattern_speed": ["pattern_speed2"]}
    assert bar["axis"] == ["rxy"]
    for key in bar["requires"]:
        assert "vel" not in disclose("binnd/derived/" + key, level=2)["details"]["particles"]
    assert "vel" in disclose("binnd/derived/pattern_speed2", level=2)["details"]["particles"]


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
