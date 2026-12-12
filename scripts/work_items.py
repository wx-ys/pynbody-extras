"""Shared work-item identity, file discovery and Markdown table conventions."""

from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterator

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "docs" / "work"
HISTORY = ROOT / "docs" / "history"
PREFIX = {"requirement": "REQ", "feature": "FEAT", "bug": "BUG", "task": "TASK", "spike": "SPIKE"}
ID_RE = re.compile(r"\b(?:" + "|".join(PREFIX.values()) + r")-\d{4}\b")
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def active_metadata() -> Iterator[Path]:
    """Leave invalid JSON handling to each command."""
    for path in sorted(WORK.glob("*/meta.json")):
        if not path.parent.name.startswith("_"):
            yield path


def history_paths(month: str) -> tuple[Path, Path]:
    return HISTORY / f"{month}.md", HISTORY / f"{month}.zh-CN.md"


def history_months() -> list[str]:
    """Include incomplete pairs so either language reserves an ID."""
    months = set()
    for path in HISTORY.glob("*.md"):
        month = path.name[:7]
        if re.fullmatch(r"[0-9]{4}-[0-9]{2}", month) and path in history_paths(month):
            months.add(month)
    return sorted(months)


def table_row(*values: object) -> str:
    cells = (str(value).replace("|", "\\|").replace("\n", " ") for value in values)
    return "| " + " | ".join(cells) + " |"


def split_row(line: str) -> list[str]:
    """A pipe escaped by table_row() belongs to the title."""
    return [part.strip() for part in re.split(r"(?<!\\)\|", line.strip().removeprefix("|").removesuffix("|"))]
