"""A contributor can descend from the repository guide to a package and its tests."""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "pynbodyext"


@pytest.mark.parametrize("filename", ["README.md", "AGENTS.md"])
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
            if guide.parent != ROOT:
                assert target.exists(), f"Broken link in {guide.relative_to(ROOT)} to {path}"
            if target.is_relative_to(PACKAGE) and target.name == filename:
                pending.append(target)
    expected = {PACKAGE / filename}
    expected.update(p / filename for p in PACKAGE.iterdir() if (p / "__init__.py").exists())
    expected.update(p.parent / filename for p in PACKAGE.rglob("README.md"))
    assert not expected - visited, sorted(str(p.relative_to(ROOT)) for p in expected - visited)
