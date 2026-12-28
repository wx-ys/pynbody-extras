"""Shared work-item identity, file discovery and Markdown table conventions."""

from __future__ import annotations

import json
import re
import subprocess
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeGuard

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "docs" / "work"
HISTORY = ROOT / "docs" / "history"
PREFIX = {"requirement": "REQ", "feature": "FEAT", "bug": "BUG", "task": "TASK", "spike": "SPIKE"}
ID_RE = re.compile(r"\b(?:" + "|".join(PREFIX.values()) + r")-\d{4}\b")
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
RETENTION = timedelta(days=7)


def today() -> date:
    """Use the same calendar day in contributor checkouts and hosted runners."""
    return datetime.now(timezone(timedelta(hours=8))).date()


def expired(meta: dict[str, Any], as_of: date) -> bool:
    """A completion on day D stays through D+6. A stale date never closes a task."""
    completed = meta.get("completed")
    return meta.get("status") == "done" and valid_date(completed) and as_of - date.fromisoformat(completed) >= RETENTION


def validate_promotion(meta: dict[str, Any]) -> None:
    """An empty list records an explicit decision that nothing needs promotion."""
    promoted = meta.get("promoted")
    if not isinstance(promoted, list):
        raise ValueError("promoted must list durable paths or be [] after review")
    for link in promoted:
        if not isinstance(link, str) or Path(link).is_absolute():
            raise ValueError(f"promoted expects relative paths, got {link!r}")
        path = (ROOT / link).resolve()
        if (
            not path.is_relative_to(ROOT)
            or path.is_relative_to(WORK)
            or path.is_relative_to(HISTORY)
            or not path.is_file()
        ):
            raise ValueError(f"promoted must reference maintained files in this checkout, got {link!r}")


def run_git(*args: str) -> str:
    result = subprocess.run(["git", *args], check=False, cwd=ROOT, capture_output=True, encoding="utf-8")
    if result.returncode != 0:
        raise SystemExit(f"git {' '.join(args)} failed: {result.stderr.strip()}")
    return result.stdout.strip()


def claims_at(revision: str) -> tuple[set[str], set[str]]:
    """Read live and retired numbers from one tree. No parent commits are needed."""
    paths = run_git("ls-tree", "--name-only", revision, "--", "docs/work/", "docs/history/").splitlines()
    active = {Path(p).name for p in paths if p.startswith("docs/work/") and ID_RE.fullmatch(Path(p).name)}
    retired = set()
    for path in paths:
        if re.fullmatch(r"docs/history/\d{4}-\d{2}(?:\.zh-CN)?\.md", path):
            for row in run_git("show", f"{revision}:{path}").splitlines():
                cells = split_row(row)
                if len(cells) == 7 and ID_RE.fullmatch(cells[1]):
                    retired.add(cells[1])
    return active, retired


def replace_staged(pending: Path, target: Path, on_retry: Callable[[], None]) -> None:
    """Retry transient Windows locks only after refreshing or rechecking the input."""
    delays = iter((0.01, 0.02, 0.04, 0.08))
    while True:
        try:
            pending.replace(target)
            return
        except PermissionError as exc:
            delay = next(delays, None)
            if delay is None or getattr(exc, "winerror", None) not in (5, 32):
                raise
        time.sleep(delay)
        on_retry()


def temporary_links(retiring: set[str] | None = None) -> Iterator[str]:
    """Keep live guides independent of work records and prevent dangling links during cleanup."""
    if (ROOT / ".git").exists():
        files = run_git("ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", "*.md")
        paths = (ROOT / name for name in files.split("\0") if name)
    else:
        paths = ROOT.rglob("*.md")
    for path in paths:
        if not path.is_file() or path == WORK / "INDEX.md":
            continue
        if path.is_relative_to(WORK):
            if path.name == "handoff.md" or not retiring or path.relative_to(WORK).parts[0] in retiring:
                continue
        body = re.sub(r"```.*?```|`[^`\n]*`", "", path.read_text(encoding="utf-8"), flags=re.S)
        for target in re.findall(r"\]\(<?([^#\s)>]+)", body):
            if "://" in target or target.startswith(("/", "\\")) or not ID_RE.search(target):
                continue
            resolved = (path.parent / target).resolve()
            if WORK in resolved.parents:
                name = resolved.relative_to(WORK).parts[0]
                if ID_RE.fullmatch(name) and (retiring is None or name in retiring):
                    yield f"{path.relative_to(ROOT)}: cite {name} by ID or permanent commit link before cleanup"


def valid_date(value: object) -> TypeGuard[str]:
    if not isinstance(value, str) or not DATE_RE.fullmatch(value):
        return False
    try:
        date.fromisoformat(value)
    except ValueError:
        return False
    return True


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
        for key in ("title_en", "title_zh"):
            if not isinstance(meta.get(key), str) or not meta[key].strip():
                raise ValueError(f"{key} is empty or invalid")
        for key in ("pr", "issue"):
            if meta.get(key) is not None and (type(meta[key]) is not int or meta[key] < (1 if key == "pr" else 0)):
                raise ValueError(f"{key} must be a valid integer or null")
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


def history_navigation(months: set[str]) -> Iterator[tuple[Path, str]]:
    """Yield only monthly index pages that need to change."""
    for suffix in (".md", ".zh-CN.md"):
        path = HISTORY / f"README{suffix}"
        if path.exists():
            source = path.read_text(encoding="utf-8")
            links = " · ".join(f"[{m}]({m}{suffix})" for m in sorted(months, reverse=True))
            navigation = "<!-- months -->\n" + (f"\n{links}" if links else "")
            updated = re.sub(r"(?m)^<!-- months -->\n(?:\n\[.*)?", navigation, source)
            if source != updated:
                yield path, updated


def table_row(*values: object) -> str:
    cells = (" ".join(str(value).splitlines()).replace("|", "\\|") for value in values)
    return "| " + " | ".join(cells) + " |"


def split_row(line: str) -> list[str]:
    """A pipe escaped by table_row() belongs to the title."""
    return [part.strip() for part in re.split(r"(?<!\\)\|", line.strip().removeprefix("|").removesuffix("|"))]
