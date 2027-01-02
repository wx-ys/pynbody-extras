"""A contributor can descend from the repository guide to a package and its tests."""

import ast
import re
from importlib import import_module
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "pynbodyext"


@pytest.mark.parametrize("suffix", [".md", ".zh-CN.md"])
def test_science_index_links_every_topical_guide_in_its_language(suffix):
    docs = ROOT / "docs"
    index = docs / f"README{suffix}"
    targets = set(re.findall(r"\]\(([^)#\s]+)", index.read_text(encoding="utf-8")))
    for guide in docs.glob("*.md"):
        if guide.name.startswith("README") or guide.name.endswith(".zh-CN.md"):
            continue
        assert guide.with_suffix(suffix).name in targets, index.name


def markdown_sources():
    yield from ROOT.glob("*.md")
    for area in ("pynbodyext", "docs", "tests", "scripts", "benchmarks", "cpp", "examples"):
        yield from (ROOT / area).rglob("*.md")


def test_documentation_links_survive_source_moves_and_archiving():
    broken = []
    for path in markdown_sources():
        if path.name == "handoff.md":  # Append-only logs describe the checkout at the time.
            continue
        body = re.sub(r"```.*?```|`[^`\n]*`", "", path.read_text(encoding="utf-8"), flags=re.S)
        for target in re.findall(r"\[[^\]]+\]\(([^)#\s]+)", body):
            if "://" not in target and not (path.parent / target).exists():
                broken.append((path.relative_to(ROOT).as_posix(), target))
    assert not broken, broken


@pytest.mark.parametrize("filename", ["README.md", "AGENTS.md", "README.zh-CN.md"])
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


def test_translations_cover_readmes_and_usage_guides_only():
    docs = ROOT / "docs"
    guides = {
        p for p in markdown_sources() if p.name == "README.md" and p.parent not in {docs / "design", docs / "history"}
    }
    guides.update(p for p in docs.glob("*.md") if not p.name.endswith(".zh-CN.md"))
    guides.update(docs / "agent" / f"{topic}.md" for topic in ("actions", "bars", "disclosure", "workflows"))
    translations = {p for p in markdown_sources() if p.name.endswith("zh-CN.md")}
    assert translations == {p.with_suffix(".zh-CN.md") for p in guides}
    for guide in guides:
        translation = guide.with_suffix(".zh-CN.md")
        english = guide.read_text(encoding="utf-8")
        assert translation.is_file(), guide
        chinese = translation.read_text(encoding="utf-8")
        assert f"]({translation.name})" in english, guide
        assert f"]({guide.name})" in chinese, translation
        assert re.search(r"^# .*?[\u4e00-\u9fff]", chinese, re.MULTILINE), translation


def test_contributor_guides_are_english():
    guides = [
        ROOT / "AGENTS.md",
        ROOT / "CONTEXT.md",
        ROOT / "docs/design/architecture.md",
        *PACKAGE.rglob("AGENTS.md"),
    ]
    for guide in guides:
        assert not re.search(r"[\u4e00-\u9fff]", guide.read_text(encoding="utf-8")), guide


@pytest.mark.parametrize("filename", ["README.md", "README.zh-CN.md"])
def test_measurement_index_maps_public_names_to_their_source(filename):
    from pynbodyext import properties

    guide = (PACKAGE / "properties" / filename).read_text(encoding="utf-8")
    rows = re.findall(r"^\| `\w+` \| \[[^\]]+\]\(([.\w/]+)\.py\) \| [^|]+ \| (.+) \|$", guide, re.MULTILINE)
    documented = []
    for module, names in rows:
        path = (PACKAGE / "properties" / (module + ".py")).resolve()
        source = import_module(".".join(path.relative_to(ROOT).with_suffix("").parts))
        assert Path(source.__file__).resolve() == path
        for name in re.findall(r"`(\w+)`", names):
            assert getattr(properties, name) is getattr(source, name), name
            documented.append(name)
    assert len(documented) == len(set(documented))
    assert set(documented) == set(properties.__all__)


def test_python_modules_introduce_their_role():
    missing = []
    for area in ("pynbodyext", "examples", "benchmarks", "scripts"):
        for path in (ROOT / area).rglob("*.py"):
            if not ast.get_docstring(ast.parse(path.read_bytes(), filename=str(path))):
                missing.append(path.relative_to(ROOT).as_posix())
    assert not missing, sorted(missing)


def test_current_guide_sections_survive_heading_changes():
    """Follow internal fragments as well as files, without treating fenced samples as headings."""
    from functools import cache
    from urllib.parse import unquote

    from scripts.disclosure_guides import markdown_lines

    @cache
    def anchors(path):
        body = path.read_text(encoding="utf-8")
        names = set(re.findall(r'<a\s+(?:id|name)="([^"]+)"', body))
        for line, outside in markdown_lines(body.splitlines()):
            if outside and (heading := re.match(r"^#+ (.*)", line)):
                label = re.sub(r"[^\w -]", "", heading[1].casefold()).replace(" ", "-")
                unique, index = label, 0
                while unique in names:
                    index += 1
                    unique = f"{label}-{index}"
                names.add(unique)
        return names

    broken = []
    for path in markdown_sources():
        if path.is_relative_to(ROOT / "docs/work") or path.is_relative_to(ROOT / "docs/history"):
            continue
        for line, outside in markdown_lines(path.read_text(encoding="utf-8").splitlines()):
            if not outside:
                continue
            for link in re.findall(r"\]\(([^)\s]*#[^)\s]+)\)", re.sub(r"`[^`]*`", "", line)):
                if "://" in link:
                    continue
                filename, _, fragment = unquote(link).partition("#")
                target = (path.parent / filename).resolve() if filename else path
                if target.suffix == ".md" and (not target.is_file() or fragment not in anchors(target)):
                    broken.append((path.relative_to(ROOT).as_posix(), link))
    assert not broken, broken
