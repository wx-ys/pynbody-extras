"""Shared work-item identity, file discovery and Markdown table conventions."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Iterator

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "docs" / "work"
HISTORY = ROOT / "docs" / "history"
PREFIX = {"requirement": "REQ", "feature": "FEAT", "bug": "BUG", "task": "TASK", "spike": "SPIKE"}
ID_RE = re.compile(r"\b(?:" + "|".join(PREFIX.values()) + r")-\d{4}\b")
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def active_metadata() -> Iterator[Path]:
    """A numbered directory claims its ID even before meta.json is written."""
    for folder in sorted(WORK.iterdir()):
        if folder.name.startswith("_") or not folder.is_dir():
            continue
        path = folder / "meta.json"
        if ID_RE.fullmatch(folder.name) or path.is_file():
            yield path


def validate_identity(item_id: str, kind: object) -> None:
    """Use the same ID/type contract for active records and both history ledgers."""
    if not ID_RE.fullmatch(item_id):
        raise ValueError(f"invalid id {item_id!r}")
    if not isinstance(kind, str) or PREFIX.get(kind) != item_id.partition("-")[0]:
        raise ValueError(f"invalid type {kind!r} for {item_id}")


def read_metadata(path: Path) -> dict[str, Any]:
    """Read the record even if the folder and metadata claim different IDs."""
    meta = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(meta, dict):
        raise ValueError("expected a JSON object")
    return meta


def load_item(path: Path) -> dict[str, Any]:
    """Only verified identities may be published to the index or history."""
    try:
        meta = read_metadata(path)
        if meta.get("id") != path.parent.name:
            raise ValueError(f"meta.id {meta.get('id')!r} does not match {path.parent.name}")
        validate_identity(meta["id"], meta.get("type"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"{path}: {exc}") from exc
    return meta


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
