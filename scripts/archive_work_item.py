#!/usr/bin/env python3
"""Archive a completed work item into the monthly bilingual history ledger."""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING or __package__:
    from . import render_index, work_items as work
else:
    import render_index
    import work_items as work

PYPROJECT = work.ROOT / "pyproject.toml"


def run_git(*args: str) -> str:
    result = subprocess.run(["git", *args], check=False, cwd=work.ROOT, capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit(f"git {' '.join(args)} failed: {result.stderr.strip()}")
    return result.stdout.strip()


def repo_url() -> str:
    text = PYPROJECT.read_text(encoding="utf-8")
    match = re.search(r'^Repository\s*=\s*"([^"]+)"', text, re.MULTILINE)
    if match is None:
        raise SystemExit("pyproject.toml has no [project.urls] Repository")
    return match.group(1).rstrip("/")


def header(month: str, *, chinese: bool) -> str:
    if chinese:
        return (
            f"# 历史记录 — {month}\n\n"
            f"[English]({month}.md) | [简体中文]({month}.zh-CN.md)\n\n"
            "已归档工作项。Commit 链接指向最后一个仍包含 "
            "`docs/work/<ID>/` 完整记录的提交。\n\n"
            "| 日期 | ID | 类型 | 概要 | Commit | 详情 | PR |\n"
            "|------|----|------|------|--------|------|----|\n"
        )
    return (
        f"# History — {month}\n\n"
        f"[English]({month}.md) | [简体中文]({month}.zh-CN.md)\n\n"
        "Archived work items. The commit link is the last commit that contains "
        "the full work item under `docs/work/<ID>/`.\n\n"
        "| Date | ID | Type | Summary | Commit | Details | PR |\n"
        "|------|----|------|---------|--------|---------|----|\n"
    )


def append_row(path: Path, row: str, month: str, *, chinese: bool) -> None:
    if not path.exists():
        path.write_text(header(month, chinese=chinese), encoding="utf-8")
    text = path.read_text(encoding="utf-8")
    if not text.endswith("\n"):
        text += "\n"
    path.write_text(text + row + "\n", encoding="utf-8")


def archive_commit(folder: Path) -> str:
    """Verify that the current commit contains this clean work item."""
    relative = folder.relative_to(work.ROOT)
    if run_git("status", "--porcelain", "--", str(relative)):
        raise SystemExit("refusing to archive: commit the completed work item first")
    head = run_git("rev-parse", "HEAD")
    run_git("cat-file", "-e", f"{head}:{relative.as_posix()}/meta.json")
    return head


def completed_item(folder: Path) -> dict[str, Any]:
    """Validate the source before doing any Git, ledger or index work."""
    if not folder.is_dir():
        raise SystemExit(f"unknown work item: {folder}")
    try:
        meta = work.load_item(folder / "meta.json")
    except ValueError as exc:
        raise SystemExit(f"refusing to archive: {exc}") from exc
    if meta.get("status") != "done":
        raise SystemExit("refusing to archive: status must be 'done'")

    completed = str(meta.get("completed") or "")
    if not work.valid_date(completed):
        raise SystemExit("refusing to archive: meta.completed must be YYYY-MM-DD")
    for filename in ("en.md", "zh-CN.md", "handoff.md"):
        if not (folder / filename).is_file():
            raise SystemExit(f"refusing to archive: {folder / filename} is missing")
    return meta


def _snapshot(folder: Path) -> dict[Path, bytes]:
    """Cover nested evidence files and untracked additions as well as metadata."""
    return {p.relative_to(folder): p.read_bytes() for p in folder.rglob("*") if p.is_file()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--id", required=True, dest="item_id")
    args = parser.parse_args()

    if not work.ID_RE.fullmatch(args.item_id):
        raise SystemExit(f"refusing to archive: invalid work item ID {args.item_id!r}")
    folder = work.WORK / args.item_id
    meta = completed_item(folder)
    source = _snapshot(folder)
    head = archive_commit(folder)
    for path in work.HISTORY.glob("*.md"):
        if path.name.startswith("README"):
            continue
        if re.search(rf"\b{re.escape(args.item_id)}\b", path.read_text(encoding="utf-8")):
            raise SystemExit(f"refusing to archive: {args.item_id} is already in {path}")

    month = meta["completed"][:7]
    en_path, zh_path = work.history_paths(month)
    base = repo_url()
    short = head[:7]
    commit_link = f"[{short}]({base}/commit/{head})"
    details_en = f"[work item]({base}/tree/{head}/docs/work/{args.item_id})"
    details_zh = f"[工作项]({base}/tree/{head}/docs/work/{args.item_id})"
    if meta.get("pr"):
        pr_number = int(meta["pr"])
        pr_link = f"[#{pr_number}]({base}/pull/{pr_number})"
    elif meta.get("issue"):
        pr_number = int(meta["issue"])
        pr_link = f"[#{pr_number}]({base}/issues/{pr_number})"
    else:
        pr_link = "—"

    # A done item is already invisible in the open queue. Publish before
    # touching history and never replay that snapshot after other writers.
    try:
        render_index.write_index()
        if work.load_item(folder / "meta.json") != meta:
            raise ValueError(f"{args.item_id} changed during archive checks")
    except (ValueError, KeyError) as exc:
        raise SystemExit(f"refusing to archive: {exc}") from exc

    # Stage both languages before replacing either ledger. Retain the previous
    # bytes for rollback if the second replacement or source check fails.
    with TemporaryDirectory(dir=work.HISTORY) as stage:
        staged = Path(stage)
        originals = {p: p.read_bytes() if p.exists() else None for p in (en_path, zh_path)}
        for path, chinese, title, details in (
            (en_path, False, meta["title_en"], details_en),
            (zh_path, True, meta["title_zh"], details_zh),
        ):
            row = work.table_row(meta["completed"], args.item_id, meta["type"], title, commit_link, details, pr_link)
            if path.exists():
                shutil.copyfile(path, staged / path.name)
            append_row(staged / path.name, row, month, chinese=chinese)

        if _snapshot(folder) != source:
            raise SystemExit(f"{args.item_id} changed during archive")
        moved = folder.with_name(f"_{staged.name}-{args.item_id}")
        folder.rename(moved)
        published = []
        try:
            for path, original in originals.items():
                if (path.read_bytes() if path.exists() else None) != original:
                    raise SystemExit(f"{path.name} changed during archive")
                (staged / path.name).replace(path)
                published.append(path)
            if _snapshot(moved) != source:
                raise SystemExit(f"{args.item_id} changed during archive")
        except BaseException:
            if not folder.exists():
                moved.rename(folder)
            for path in published:
                previous = originals[path]
                if previous is None:
                    path.unlink()
                else:
                    path.write_bytes(previous)
            raise
        shutil.rmtree(moved)

    print(f"archived {args.item_id} at {head}")
    print(f"history: {en_path.relative_to(work.ROOT)}")
    print(f"history: {zh_path.relative_to(work.ROOT)}")
    print(f"deleted: {folder.relative_to(work.ROOT)}")
    print("review `git diff` and commit the history row plus the deletion.")


if __name__ == "__main__":
    main()
