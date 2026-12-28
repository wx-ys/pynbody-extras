#!/usr/bin/env python3
"""Validate the bilingual work-item layout and the generated index."""

from __future__ import annotations

import argparse
import json
import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

if TYPE_CHECKING or __package__:
    from . import render_index, work_items as work
else:
    import render_index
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
        date, item_id, item_type, _summary, commit, details, _pr = cells
        if not work.valid_date(date):
            errors.append(f"{path.name}: invalid date {date!r}")
        try:
            work.validate_identity(item_id, item_type)
        except ValueError as exc:
            errors.append(f"{path.name}:{number}: {exc}")
        match = re.search(r"/commit/([0-9a-f]{7,40})", commit)
        if match is None:
            errors.append(f"{path.name}: commit link missing a SHA")
            continue
        if "/tree/" in details and f"/tree/{match[1]}/docs/work/{item_id})" not in details:
            errors.append(f"{path.name}:{number}: details must point to the same commit and ID")
        found.append((item_id, match.group(1)))
    return found


def check_active(errors: list[str]) -> dict[str, dict[str, object]]:
    items = {}
    for meta_path in work.active_metadata():
        folder = meta_path.parent
        try:
            meta = work.load_item(meta_path)
        except ValueError as exc:
            errors.append(str(exc))
            continue

        # Verified folder names are unique in this directory.
        items[meta["id"]] = meta
        status = meta.get("status")
        if status not in STATUSES:
            errors.append(f"{meta_path}: invalid status {meta.get('status')!r}")
        completed = meta.get("completed")
        if completed is not None and not work.valid_date(completed):
            errors.append(f"{meta_path}: completed must be YYYY-MM-DD or null")
        if status == "done" and completed is None:
            errors.append(f"{meta_path}: status=done requires completed")
        if status == "done":
            try:
                work.validate_promotion(meta)
            except (OSError, ValueError) as exc:
                errors.append(f"{meta_path}: {exc}")
        resolution = meta.get("resolution")
        if resolution is not None and resolution not in RESOLUTIONS:
            errors.append(f"{meta_path}: invalid resolution {resolution!r}")
        related = meta.get("related")
        if related is not None and (
            not isinstance(related, list) or any(not work.ID_RE.fullmatch(str(item)) for item in related)
        ):
            errors.append(f"{meta_path}: related must be a list of work-item IDs")
        if meta.get("locales") != ["en", "zh-CN"]:
            errors.append(f"{meta_path}: locales must be ['en', 'zh-CN']")
        for key in ("created", "updated"):
            if not work.valid_date(meta.get(key)):
                errors.append(f"{meta_path}: {key} must be YYYY-MM-DD")

        for filename in ("en.md", "zh-CN.md", "handoff.md"):
            path = folder / filename
            if not path.is_file() or not path.read_text(encoding="utf-8").strip():
                errors.append(f"{path}: missing or empty")
    return items


def check_history(seen: set[str], errors: list[str]) -> set[str]:
    archived: set[str] = set()
    for odd in work.HISTORY.glob("[0-9][0-9][0-9][0-9].md"):
        errors.append(f"{odd}: use a monthly file (YYYY-MM.md), not a yearly file")

    months = work.history_months()
    for path, _ in work.history_navigation(set(months)):
        errors.append(f"{path}: stale monthly navigation")
    for month in months:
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


def check_claims(base: str, items: dict[str, dict[str, object]], archived: set[str], errors: list[str]) -> None:
    """Compare two trees without walking history, including in a shallow PR checkout."""
    revision = work.run_git("rev-parse", "--verify", "--end-of-options", f"{base}^{{commit}}")
    old_ids, retired = work.claims_at(revision)
    for item_id in sorted(old_ids - items.keys()):
        if item_id not in archived:
            errors.append(f"{item_id}: removed without reserving its ID in the history index")
        elif not work.expired(
            json.loads(work.run_git("show", f"{revision}:docs/work/{item_id}/meta.json")), work.today()
        ):
            errors.append(f"{item_id}: removal before completion and retention in the base branch")
    for item_id in sorted(retired - archived):
        errors.append(f"{item_id}: historical reservation removed or reused")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", help="protect the ID reservations in this revision")
    parser.add_argument("--check-retention", action="store_true", help="fail on expired completed items")
    args = parser.parse_args()
    errors: list[str] = []
    items = check_active(errors)
    archived = check_history(set(items), errors)
    errors.extend(work.temporary_links())
    if args.base:
        check_claims(args.base, items, archived, errors)
    today = work.today()
    due = [name for name, meta in items.items() if work.expired(meta, today)]
    if due:
        report = f"retention due on {today} (+08): {', '.join(due)}. Run make docs-index."
        if args.check_retention:
            errors.append(report)
        else:
            print(report)
    if not errors:
        try:
            render_index.check_index(render_index.render(list(items.values())))
        except ValueError as exc:
            errors.append(str(exc))

    if errors:
        print("\n".join(f"- {error}" for error in errors))
        raise SystemExit(1)
    print(f"docs ok: {len(items)} work items, {len(archived)} archived")


if __name__ == "__main__":
    main()
