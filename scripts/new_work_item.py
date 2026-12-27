#!/usr/bin/env python3
"""Create a new bilingual work item under ``docs/work``."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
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


def reserve_id(kind: str) -> str:
    """Reserve a number before copying. Linked worktrees share atomic, persistent claims."""
    prefix = work.PREFIX[kind]
    ids = managed_ids()
    claims = None
    if (work.ROOT / ".git").exists():
        common = Path(work.run_git("rev-parse", "--path-format=absolute", "--git-common-dir"))
        claims = common / "work-item-ids"
        claims.mkdir(exist_ok=True)
        ids.update(p.name for p in claims.iterdir())
        # A linked checkout can predate main, which need not be checked out anywhere.
        revisions = work.run_git(
            "for-each-ref", "--format=%(objectname)", "refs/heads/main", "refs/remotes/origin/main"
        )
        for revision in set(revisions.splitlines()):
            ids.update(*work.claims_at(revision))
        # Also see in-flight work created before the allocator was installed.
        for field in work.run_git("worktree", "list", "--porcelain", "-z").split("\0"):
            if field.startswith("worktree "):
                docs = Path(field.removeprefix("worktree ")) / "docs"
                ids.update(p.name for p in (docs / "work").glob(f"{prefix}-*"))
                for ledger in (docs / "history").glob("[0-9]*.md"):
                    ids.update(work.ID_RE.findall(ledger.read_text(encoding="utf-8")))
    numbers = [int(item.split("-")[1]) for item in ids if item.startswith(f"{prefix}-") and work.ID_RE.fullmatch(item)]
    for number in range(max(numbers, default=0) + 1, 10_000):
        item_id = f"{prefix}-{number:04d}"
        if claims is not None:
            try:
                (claims / item_id).touch(exist_ok=False)
            except FileExistsError:
                continue
        return item_id
    raise SystemExit(f"cannot allocate {prefix}: no four-digit IDs left")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--type", required=True, choices=sorted(work.PREFIX))
    parser.add_argument("--title-en", required=True)
    parser.add_argument("--title-zh", required=True)
    args = parser.parse_args()

    item_id = reserve_id(args.type)
    target = work.WORK / item_id
    if target.exists():
        raise SystemExit(f"{target} already exists")

    shutil.copytree(TEMPLATE, target)
    today = work.today().isoformat()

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
