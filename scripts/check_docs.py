#!/usr/bin/env python3
"""Validate the bilingual work-item layout and the generated index."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

if __package__:
    from . import work_items as work
else:
    import work_items as work

STATUSES = {"draft", "ready", "in-progress", "blocked", "review", "done", "archived"}
RESOLUTIONS = {"fixed", "implemented", "wontfix", "duplicate", "obsolete"}


def history_pairs(path: Path, errors: list[str]) -> list[tuple[str, str]]:
    """Preserve order and duplicate rows when checking the two ledgers."""
    found: list[tuple[str, str]] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip().startswith("|"):
            continue
        cells = work.split_row(line)
        if len(cells) != 7:
            errors.append(f"{path.name}:{number}: expected 7 columns, got {len(cells)}")
            continue
        if (cells[0] in {"Date", "日期"} and cells[1] == "ID") or all(re.fullmatch(r":?-+:?", cell) for cell in cells):
            continue
        date, item_id, item_type, _summary, commit, _details, _pr = cells
        if not work.DATE_RE.fullmatch(date):
            errors.append(f"{path.name}: invalid date {date!r}")
        if not work.ID_RE.fullmatch(item_id):
            errors.append(f"{path.name}: invalid id {item_id!r}")
        if item_type not in work.PREFIX:
            errors.append(f"{path.name}: invalid type {item_type!r}")
        match = re.search(r"/commit/([0-9a-f]{7,40})", commit)
        if match is None:
            errors.append(f"{path.name}: commit link missing a SHA")
            continue
        found.append((item_id, match.group(1)))
    return found


def check_active(errors: list[str]) -> set[str]:
    seen: set[str] = set()
    for meta_path in work.active_metadata():
        folder = meta_path.parent
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"{meta_path}: invalid JSON: {exc}")
            continue

        item_id = str(meta.get("id", ""))
        if not work.ID_RE.fullmatch(item_id):
            errors.append(f"{meta_path}: invalid id {item_id!r}")
        if item_id in seen:
            errors.append(f"{meta_path}: duplicate id {item_id!r}")
        seen.add(item_id)
        if folder.name != item_id:
            errors.append(f"{meta_path}: folder {folder.name!r} != id {item_id!r}")
        if meta.get("type") not in work.PREFIX:
            errors.append(f"{meta_path}: invalid type {meta.get('type')!r}")
        status = meta.get("status")
        if status not in STATUSES:
            errors.append(f"{meta_path}: invalid status {meta.get('status')!r}")
        completed = meta.get("completed")
        if completed is not None and not work.DATE_RE.fullmatch(str(completed)):
            errors.append(f"{meta_path}: completed must be YYYY-MM-DD or null")
        if status == "done" and completed is None:
            errors.append(f"{meta_path}: status=done requires completed")
        resolution = meta.get("resolution")
        if resolution is not None and resolution not in RESOLUTIONS:
            errors.append(f"{meta_path}: invalid resolution {resolution!r}")
        if meta.get("pr") is not None and not isinstance(meta.get("pr"), int):
            errors.append(f"{meta_path}: pr must be an integer or null")
        related = meta.get("related")
        if related is not None and (
            not isinstance(related, list) or any(not work.ID_RE.fullmatch(str(item)) for item in related)
        ):
            errors.append(f"{meta_path}: related must be a list of work-item IDs")
        if not str(meta.get("title_en", "")).strip():
            errors.append(f"{meta_path}: title_en is empty")
        if not str(meta.get("title_zh", "")).strip():
            errors.append(f"{meta_path}: title_zh is empty")
        if meta.get("locales") != ["en", "zh-CN"]:
            errors.append(f"{meta_path}: locales must be ['en', 'zh-CN']")
        for key in ("created", "updated"):
            if not work.DATE_RE.fullmatch(str(meta.get(key, ""))):
                errors.append(f"{meta_path}: {key} must be YYYY-MM-DD")

        for filename in ("en.md", "zh-CN.md"):
            path = folder / filename
            if not path.is_file() or not path.read_text(encoding="utf-8").strip():
                errors.append(f"{path}: missing or empty")
        handoff = folder / "handoff.md"
        if not handoff.is_file() or not handoff.read_text(encoding="utf-8").strip():
            errors.append(f"{handoff}: missing or empty")

    return seen


def check_history(seen: set[str], errors: list[str]) -> set[str]:
    archived: set[str] = set()
    for odd in work.HISTORY.glob("[0-9][0-9][0-9][0-9].md"):
        errors.append(f"{odd}: use a monthly file (YYYY-MM.md), not a yearly file")

    for month in work.history_months():
        en_path, zh_path = work.history_paths(month)
        if not en_path.exists() or not zh_path.exists():
            errors.append(f"{work.HISTORY}: monthly English/Chinese files do not pair: {month}")
            continue
        en_pairs = history_pairs(en_path, errors)
        zh_pairs = history_pairs(zh_path, errors)
        if en_pairs != zh_pairs:
            errors.append(f"{work.HISTORY / month}: English and Chinese rows do not match")
        for item_id, _sha in en_pairs:
            if item_id in archived:
                errors.append(f"{month}.md: duplicate archived id {item_id!r}")
            archived.add(item_id)
            if item_id in seen:
                errors.append(f"{month}.md: archived id {item_id!r} is still active in docs/work")

    return archived


def main() -> None:
    errors: list[str] = []
    seen = check_active(errors)
    archived = check_history(seen, errors)
    index_check = subprocess.run(
        [sys.executable, str(work.ROOT / "scripts" / "render_index.py"), "--check"],
        check=False,
        capture_output=True,
        text=True,
    )
    if index_check.returncode != 0:
        message = index_check.stdout.strip() or index_check.stderr.strip() or "INDEX.md is stale"
        errors.append(message)

    if errors:
        print("\n".join(f"- {error}" for error in errors))
        raise SystemExit(1)
    print(f"docs ok: {len(seen)} work items, {len(archived)} archived")


if __name__ == "__main__":
    main()
