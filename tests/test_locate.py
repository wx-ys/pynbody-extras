"""Check source navigation against executable imports and installed catalogue entries."""

import ast
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_import_evidence_uses_the_architecture_graph_branches():
    from import_graph import runtime_import_nodes

    tree = ast.parse(
        "if TYPE_CHECKING:\n"
        "    from . import excluded\n"
        "else:\n"
        "    import immediate\n"
        "def deferred():\n"
        "    from . import member as alias\n"
    )
    assert [node.lineno for node in runtime_import_nodes(tree, eager_only=True)] == [4]
    assert [node.lineno for node in runtime_import_nodes(tree)] == [4, 6]


@pytest.mark.parametrize(
    ("query", "role", "source", "name", "test", "dependency"),
    [
        (
            "calculator/AbundanceProfile",
            "measurement",
            "extensions/properties/abundance.py",
            "AbundanceProfile",
            "abundance_profile",
            "pynbodyext.kernels.abundance",
        ),
        (
            "pynbodyext.properties.SurfaceMassFlux",
            "postprocessor",
            "extensions/postprocessors/surfaces.py",
            "SurfaceMassFlux",
            "surfaces",
            "pynbodyext.kernels.surfaces.surface_mass_flux",
        ),
        ("surface_mass_flux", "function", "kernels/surfaces.py", "surface_mass_flux", "surfaces", None),
        ("SavedResultRef", "record", "calculate/study/table.py", "SavedResultRef", "study_receipt_reads", None),
    ],
)
def test_owner_ranges_and_local_validation_for_four_changes(query, role, source, name, test, dependency):
    from scripts.locate import locate

    result = locate(query)
    path, span = result["definition"].split(":")
    assert path == "pynbodyext/" + source
    first, last = map(int, span.split("-"))
    lines = (ROOT / path).read_text(encoding="utf-8").splitlines()
    assert ast.parse("\n".join(lines[first - 1 : last])).body[0].name == name
    assert result["role"] == role
    assert f"tests/test_{test}.py" in result["tests"]
    assert result["integration"]
    assert all((ROOT / path).is_file() for path in result["integration"] + result["tests"])
    assert any("AGENTS.md" in path for path in result["guides"])
    if dependency:
        assert dependency in result["dependencies"]
        assert f"pynbodyext.properties.{name}" in result["exports"]
    if name == "surface_mass_flux":
        assert result["tests"][0] == "tests/test_surfaces.py"
        assert any(site.startswith("pynbodyext/extensions/postprocessors/surfaces.py:") for site in result["callers"])
        assert "pynbodyext.kernels.surfaces._sample" in result["dependencies"]
    if role in ("measurement", "postprocessor"):
        assert "tests/test_property_providers.py" in result["integration"][:4]
    if role == "postprocessor":
        assert "tests/test_postprocessors.py" in result["integration"][:4]
    if name == "SavedResultRef":
        assert "tests/test_study_table.py" in result["integration"][:4]
        assert any(s.startswith(path + ":") for s in result["callers"])
        assert "pynbodyext/viz/interactive/_recording.py" in result["consumers"]
        assert "pynbodyext/viz/storage.py" in result["consumers"]
        for indirect in ("lightcone", "torque_models", "viz_storage"):
            assert f"tests/test_{indirect}.py" in result["integration"]
        for site in ("database/study", "analysis/histories/trajectories"):
            assert any(s.startswith(f"pynbodyext/{site}.py:") for s in result["callers"])
        assert any(s.startswith("pynbodyext/database/REFERENCE.md:") for s in result["guides"])
        assert "tests/test_particle_trajectories.py" in result["integration"]


def test_facade_and_module_aliases_point_back_to_the_implementation():
    from scripts.locate import import_sites

    aliases = {"pynbodyext.kernels.surfaces.surface_mass_flux", "pynbodyext.properties.surface_mass_flux"}
    tree = ast.parse(
        "from pynbodyext.properties import surface_mass_flux as flux\n"
        "from pynbodyext import properties as p\n"
        "from .kernels import surfaces\n"
        "from unrelated import surface_mass_flux\n"
        "if TYPE_CHECKING:\n"
        "    from pynbodyext.properties import surface_mass_flux\n"
        "p.surface_mass_flux(mesh, v)\n"
        "surfaces.surface_mass_flux(mesh, v)\n"
    )
    assert set(import_sites(tree, "pynbodyext", aliases)) == {1, 7, 8}


def test_tool_ids_ambiguity_and_live_private_symbols():
    from scripts.locate import locate

    with pytest.raises(ValueError, match="calculator/ImageClumps") as exc:
        locate("ImageClumps")
    assert "post/image.clumps" in str(exc.value)
    post = locate("post/image.smooth")
    assert post["definition"].startswith("pynbodyext/extensions/image_posts/transforms.py:")
    assert "tests/test_registry_audit.py" in post["tests"]
    column = locate("binnd/derived/A2")
    assert column["role"] == "derived"
    assert "tests/test_bin_radial_science.py" in column["tests"]
    assert column["definition"].startswith("pynbodyext/extensions/bin_derived/radial.py:")
    private = locate("pynbodyext.kernels.abundance._pair")
    assert private["definition"].startswith("pynbodyext/kernels/abundance.py:")
    assert private["exports"] == []
    assert locate("pynbodyext/database/_receipts.py")["role"] == "module"


def test_unpublished_method_and_instance_uses(monkeypatch):
    from scripts.locate import catalogue, locate

    for name in list(catalogue()["aliases"]):
        if name.endswith(".cells_for_label"):
            monkeypatch.delitem(catalogue()["aliases"], name)
    result = locate("TimelineView.cells_for_label")
    assert result["definition"].startswith("pynbodyext/calculate/study/table.py:")
    assert result["tests"][0] == "tests/test_branch_study.py"
    assert any(s.startswith("pynbodyext/viz/tracking.py:") for s in result["callers"])
    assert any(s.startswith("pynbodyext/calculate/study/table.py:") for s in result["callers"])
    assert "tests/test_viz_tracking.py" in result["integration"]
    assert "tests/test_lightcone.py" in result["integration"]


def test_reexported_alias_follows_its_defining_binding():
    from scripts.locate import locate

    result = locate("pynbodyext.calculate.Bin1DResult")
    assert result["symbol"] == "pynbodyext.calculate.bins.result.Bin1DResult"
    assert locate("pynbodyext.calculate.result.NodeKind")["symbol"] == "pynbodyext.calculate.result.enums.NodeKind"


def test_capability_and_contract_search_and_bounded_cli():
    from scripts.locate import find

    result = find("particle cache")
    assert any("particle_cache" in api for api in result["api"])
    assert any("0028-particle-cache.md:" in doc for doc in result["contracts"])
    args = [sys.executable, "-I", "-S", "scripts/locate.py", "SavedResultRef"]
    output = subprocess.check_output([*args, "--limit", "1"], cwd=ROOT, encoding="utf-8")
    assert "python -m pytest" in output and "--json" in output
    full = json.loads(subprocess.check_output([*args, "--json"], cwd=ROOT))
    assert len(full["callers"]) > 1


def test_contract_hits_exclude_fenced_headings(monkeypatch, tmp_path):
    from scripts import locate

    path = tmp_path / "REFERENCE.md"
    path.write_text("# Title\n   ~~~\n## Example\n   ~~~~\n## Contract\nBody\n", encoding="utf-8")
    monkeypatch.setattr(locate, "guides", lambda: [path])
    assert [(first, last) for _, first, last, _ in locate.sections()] == [(1, 4), (5, 6)]
