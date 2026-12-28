#!/usr/bin/env python3
"""Remove expired records and keep one bilingual index row pointing to Git."""

from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING or __package__:
    from . import render_index, work_items as work
else:
    import render_index
    import work_items as work

PYPROJECT = work.ROOT / "pyproject.toml"
run_git = work.run_git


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
    if run_git("status", "--porcelain", "--ignored", "--untracked-files=all", "--", str(relative)):
        raise SystemExit("refusing to archive: commit the completed work item first")
    head = run_git("rev-parse", "HEAD")
    run_git("cat-file", "-e", f"{head}:{relative.as_posix()}/meta.json")
    return head


def completed_item(folder: Path) -> dict[str, Any]:
    """Validate the source before doing any Git, ledger or index work."""
    if not folder.is_dir() or folder.is_symlink() or folder.resolve() != folder:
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
    if not work.expired(meta, work.today()):
        raise SystemExit(f"refusing to archive: {folder.name} is within the seven-day retention period")
    try:
        work.validate_promotion(meta)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"refusing to archive {folder.name}: {exc}") from exc
    for filename in ("en.md", "zh-CN.md", "handoff.md"):
        if not (folder / filename).is_file():
            raise SystemExit(f"refusing to archive: {folder / filename} is missing")
    return meta


def _snapshot(folder: Path) -> dict[Path, bytes]:
    """Cover nested evidence files and untracked additions as well as metadata."""
    return {p.relative_to(folder): p.read_bytes() for p in folder.rglob("*") if p.is_file()}


def _stage_rows(staged: Path, meta: dict[str, Any], head: str) -> dict[Path, bytes | None]:
    item_id = meta["id"]
    month = meta["completed"][:7]
    en_path, zh_path = work.history_paths(month)
    base = repo_url()
    short = head[:7]
    commit_link = f"[{short}]({base}/commit/{head})"
    details_en = f"[work item]({base}/tree/{head}/docs/work/{item_id})"
    details_zh = f"[工作项]({base}/tree/{head}/docs/work/{item_id})"
    if meta.get("pr"):
        pr_number = int(meta["pr"])
        pr_link = f"[#{pr_number}]({base}/pull/{pr_number})"
    elif meta.get("issue"):
        pr_number = int(meta["issue"])
        pr_link = f"[#{pr_number}]({base}/issues/{pr_number})"
    else:
        pr_link = "—"
    originals = {p: p.read_bytes() if p.exists() else None for p in (en_path, zh_path)}
    for path, chinese, title, details in (
        (en_path, False, meta["title_en"], details_en),
        (zh_path, True, meta["title_zh"], details_zh),
    ):
        row = work.table_row(meta["completed"], item_id, meta["type"], title, commit_link, details, pr_link)
        if path.exists():
            shutil.copyfile(path, staged / path.name)
        append_row(staged / path.name, row, month, chinese=chinese)
    for path, text in work.history_navigation(set(work.history_months()) | {month}):
        originals[path] = path.read_bytes()
        (staged / path.name).write_text(text, encoding="utf-8")
    return originals


def _publish(pending: Path, path: Path, original: bytes | None) -> None:
    def check() -> None:
        if (path.read_bytes() if path.exists() else None) != original:
            raise SystemExit(f"{path.name} changed during archive")

    check()
    work.replace_staged(pending, path, check)


def archive(item_id: str, *, refresh: bool) -> None:
    if not work.ID_RE.fullmatch(item_id):
        raise SystemExit(f"refusing to archive: invalid work item ID {item_id!r}")
    folder = work.WORK / item_id
    meta = completed_item(folder)
    source = _snapshot(folder)
    head = archive_commit(folder)
    for path in work.HISTORY.glob("[0-9]*.md"):
        if re.search(rf"\b{re.escape(item_id)}\b", path.read_text(encoding="utf-8")):
            raise SystemExit(f"refusing to archive: {item_id} is already in {path}")

    # A done item is already invisible in the open queue. Publish before
    # touching history and never replay that snapshot after other writers.
    try:
        if refresh:
            render_index.write_index()
        if work.load_item(folder / "meta.json") != meta:
            raise ValueError(f"{item_id} changed during archive checks")
    except (ValueError, KeyError) as exc:
        raise SystemExit(f"refusing to archive: {exc}") from exc

    # Stage both languages before replacing either ledger. Retain the previous
    # bytes for rollback if the second replacement or source check fails.
    with TemporaryDirectory(dir=work.HISTORY) as stage:
        staged = Path(stage)
        originals = _stage_rows(staged, meta, head)

        if _snapshot(folder) != source:
            raise SystemExit(f"{item_id} changed during archive")
        moved = folder.with_name(f"_{staged.name}-{item_id}")
        folder.rename(moved)
        published = []
        try:
            for path, original in originals.items():
                _publish(staged / path.name, path, original)
                published.append(path)
            if _snapshot(moved) != source:
                raise SystemExit(f"{item_id} changed during archive")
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

    print(f"retired {item_id} at {head}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--id", dest="item_id")
    group.add_argument("--expired", action="store_true", help="refresh the queue and retire all expired records")
    args = parser.parse_args()
    if args.item_id is not None:
        if work.ID_RE.fullmatch(args.item_id):
            check_links({args.item_id})
        archive(args.item_id, refresh=True)
        return
    try:
        today = work.today()
        due = [meta["id"] for meta in render_index.load_items() if work.expired(meta, today)]
        if due:
            check_links(set(due))
        render_index.write_index()
    except (KeyError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    for item_id in due:
        archive(item_id, refresh=False)
    print(f"retired {len(due)} work items")


def check_links(retiring: set[str]) -> None:
    blockers = list(work.temporary_links(retiring))
    if blockers:
        raise SystemExit("\n".join(blockers))


if __name__ == "__main__":
    main()
