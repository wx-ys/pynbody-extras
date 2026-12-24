"""A contributor can descend from the repository guide to a package and its tests."""

import ast
import re
from importlib import import_module
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "pynbodyext"


@pytest.mark.parametrize("filename", ["README.md", "AGENTS.md", "README.zh-CN.md", "AGENTS.zh-CN.md"])
def test_package_guides_are_reachable_and_links_resolve(filename):
    pending = [ROOT / filename]
    visited = set()
    while pending:
        guide = pending.pop()
        if guide in visited:
            continue
        visited.add(guide)
        for path in re.findall(r"\[[^\]]+\]\(([^)#\s]+)", guide.read_text(encoding="utf-8")):
            if "://" in path:
                continue
            target = (guide.parent / path).resolve()
            assert target.exists(), f"Broken link in {guide.relative_to(ROOT)} to {path}"
            if target.is_relative_to(PACKAGE) and target.name == filename:
                pending.append(target)
    expected = {PACKAGE / filename}
    expected.update(p / filename for p in PACKAGE.iterdir() if (p / "__init__.py").exists())
    expected.update(p.parent / filename for p in PACKAGE.rglob("README.md"))
    assert not expected - visited, sorted(str(p.relative_to(ROOT)) for p in expected - visited)


def test_english_guides_and_chinese_translations():
    guides = [ROOT / "AGENTS.md", ROOT / "CONTEXT.md", ROOT / "docs/design/architecture.md"]
    guides.extend(
        ROOT / area / "README.md"
        for area in ("", "examples", "benchmarks", "cpp", "scripts", "tests", "docs", "docs/design")
    )
    for filename in ("README.md", "AGENTS.md", "MIGRATION.md"):
        guides.extend(PACKAGE.rglob(filename))
    for guide in guides:
        translation = guide.with_suffix(".zh-CN.md")
        english = guide.read_text(encoding="utf-8")
        assert translation.is_file(), guide
        chinese = translation.read_text(encoding="utf-8")
        assert f"]({translation.name})" in english, guide
        assert f"]({guide.name})" in chinese, translation
        # The language switch may use the native name of the language.
        body = english.replace(f"[中文]({translation.name})", "").replace(f"[简体中文]({translation.name})", "")
        assert not re.search(r"[\u4e00-\u9fff]", body), guide
        assert re.search(r"^# .*?[\u4e00-\u9fff]", chinese, re.MULTILINE), translation


@pytest.mark.parametrize("filename", ["README.md", "README.zh-CN.md"])
def test_measurement_index_maps_public_names_to_their_source(filename):
    from pynbodyext import properties

    guide = (PACKAGE / "properties" / filename).read_text(encoding="utf-8")
    rows = re.findall(r"^\| \[[^\]]+\]\(([\w/]+)\.py\) \| [^|]+ \| (.+) \|$", guide, re.MULTILINE)
    documented = []
    for module, names in rows:
        # surface_transport is both a module name and a public function.
        source = import_module("pynbodyext.properties." + module.replace("/", "."))
        assert Path(source.__file__).resolve() == PACKAGE / "properties" / (module + ".py")
        for name in re.findall(r"`(\w+)`", names):
            assert getattr(properties, name) is getattr(source, name), name
            documented.append(name)
    # Protocol-authored tools have a generated entry instead of a manually
    # duplicated row in each language. Check the actual installed route.
    from pynbodyext import disclose

    assert len(documented) == len(set(documented))
    assert set(documented) <= set(properties.__all__)
    for name in set(properties.__all__) - set(documented):
        public = getattr(properties, name)
        assert "Discovery\n---------" in (public.__doc__ or "")
        assert f"pynbodyext.properties.{name}" in disclose("measure", compact=True, limit=None)


def test_python_modules_introduce_their_role():
    missing = []
    for area in ("pynbodyext", "examples", "benchmarks", "scripts"):
        for path in (ROOT / area).rglob("*.py"):
            if not ast.get_docstring(ast.parse(path.read_bytes(), filename=str(path))):
                missing.append(path.relative_to(ROOT).as_posix())
    assert not missing, sorted(missing)
