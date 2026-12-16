#!/usr/bin/env python3
"""Create a new bilingual work item under ``docs/work``."""

from __future__ import annotations

import argparse
import json
import shutil
from datetime import date
from typing import TYPE_CHECKING

if TYPE_CHECKING or __package__:
    from . import work_items as work
else:
    import work_items as work

TEMPLATE = work.WORK / "_template"


def managed_ids() -> set[str]:
    """IDs already used by active or archived work items."""
    ids: set[str] = set()
    for meta_path in work.active_metadata():
        # Reserve both claims during a partial write or a directory rename.
        if work.ID_RE.fullmatch(meta_path.parent.name):
            ids.add(meta_path.parent.name)
        try:
            meta = work.read_metadata(meta_path)
        except (OSError, ValueError):
            continue
        item_id = str(meta.get("id", ""))
        if work.ID_RE.fullmatch(item_id):
            ids.add(item_id)
    for month in work.history_months():
        for path in work.history_paths(month):
            if path.exists():
                ids.update(match.group(0) for match in work.ID_RE.finditer(path.read_text(encoding="utf-8")))
    return ids


def next_id(kind: str) -> str:
    prefix = work.PREFIX[kind]
    numbers = [int(item.split("-")[1]) for item in managed_ids() if item.startswith(f"{prefix}-")]
    return f"{prefix}-{max(numbers, default=0) + 1:04d}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--type", required=True, choices=sorted(work.PREFIX))
    parser.add_argument("--title-en", required=True)
    parser.add_argument("--title-zh", required=True)
    args = parser.parse_args()

    item_id = next_id(args.type)
    try:
        work.validate_identity(item_id, args.type)
    except ValueError as exc:
        raise SystemExit(f"cannot allocate {item_id}: {exc}") from exc
    target = work.WORK / item_id
    if target.exists():
        raise SystemExit(f"{target} already exists")

    shutil.copytree(TEMPLATE, target)
    today = date.today().isoformat()

    meta_path = target / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta.update(
        {
            "id": item_id,
            "type": args.type,
            "status": "draft",
            "title_en": args.title_en,
            "title_zh": args.title_zh,
            "created": today,
            "updated": today,
        }
    )
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    replacements = {"{{ID}}": item_id, "{{TITLE_EN}}": args.title_en, "{{TITLE_ZH}}": args.title_zh, "{{DATE}}": today}
    for path in target.glob("*.md"):
        text = path.read_text(encoding="utf-8")
        for needle, value in replacements.items():
            text = text.replace(needle, value)
        path.write_text(text, encoding="utf-8")

    print(target)


if __name__ == "__main__":
    main()
