"""Collect bilingual analysis guides and example source without importing the scientific package.

The build reads current usage and extension guides. It skips maintenance instructions,
work logs, historical proposals and test data. Paired source translations are validated
at build time. The installed reader uses English. Relative links remain relative
to the original guide. Example scripts and helpers are text and are never executed.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Iterator

ROOT = Path(__file__).resolve().parents[1]
SOURCES = (
    "README.md",
    "CONTEXT.md",
    "cpp/README.md",
    "docs/*.md",
    "docs/agent/*.md",
    "docs/design/architecture.md",
    "pynbodyext/**/README.md",
    "pynbodyext/**/REFERENCE.md",
    "pynbodyext/**/MIGRATION.md",
    "examples/README.md",
    "examples/*.py",
    "examples/colors.json",
)
_FENCE = re.compile(r" {0,3}(`{3,}|~{3,})(.*)")
_HEADING = re.compile(r" {0,3}##[ \t]+(.+?)(?:[ \t]+#+)?[ \t]*")


def markdown_lines(lines: list[str]) -> Iterator[tuple[str, bool]]:
    """Keep every line and flag where a heading may start outside a fenced example."""
    fence = ""
    for line in lines:
        if marker := _FENCE.fullmatch(line):
            run, rest = marker.groups()
            if fence:
                if run.startswith(fence) and not rest.strip():
                    fence = ""
            elif run.startswith("~") or "`" not in rest:
                fence = run
        yield line, not fence


def _markdown(text: str) -> dict[str, Any]:
    """Keep the H1 introduction, then split on unfenced H2 titles in reading order."""
    first, *lines = text.splitlines()
    if not first.startswith("# "):
        raise ValueError(f"Expected a guide title on the first line, got {first!r}")
    title = first[2:].strip()
    body: list[str] = []
    sections = {title: body}
    for line, outside in markdown_lines(lines):
        if outside and (match := _HEADING.fullmatch(line)):
            heading = key = match[1]
            suffix = 2
            while key in sections:
                key = f"{heading} ({suffix})"
                suffix += 1
            # An explicit link target directly above an H2 belongs to that section.
            while body and not body[-1].strip():
                body.pop()
            body = [body.pop(), ""] if body and body[-1].startswith("<a id=") else []
            sections[key] = body
        else:
            body.append(line)
    return {"title": title, "sections": {name: "\n".join(chunk).strip("\n") for name, chunk in sections.items()}}


def guide_records() -> dict[str, dict[str, Any]]:
    """Map canonical repository paths to language variants with a title and ordered sections."""
    records = {}
    for pattern in SOURCES:
        for path in ROOT.glob(pattern):
            if path.name.endswith(".zh-CN.md"):
                continue
            text = path.read_text(encoding="utf-8")
            if path.suffix == ".md":
                variants = {"en": _markdown(text)}
                translation = path.with_suffix(".zh-CN.md")
                if translation.is_file():
                    variants["zh-CN"] = _markdown(translation.read_text(encoding="utf-8"))
            else:
                title = path.name
                if path.suffix == ".py":
                    doc = ast.get_docstring(ast.parse(text, filename=str(path)))
                    if doc:
                        title = doc.splitlines()[0]
                variants = {"en": {"title": title, "sections": {"Source": text}}}
            records[path.relative_to(ROOT).as_posix()] = variants
    return dict(sorted(records.items()))
