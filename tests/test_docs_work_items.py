"""Keep the work-item queue and monthly history consistent."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_work_index_only_lists_unfinished_items() -> None:
    from scripts.render_index import render

    def item(number: int, status: str) -> dict[str, object]:
        return {"id": f"TASK-{number:04}", "type": "task", "status": status, "title_en": "Work"}

    items = [item(i, state) for i, state in enumerate(("draft", "ready", "in-progress", "blocked", "review"), 1)]
    closed = [item(6, "done"), item(7, "archived")]
    index = render(items + closed)
    for record in items:
        assert f"| {record['id']} |" in index
    for record in closed:
        assert str(record["id"]) not in index
    assert render(closed) == render([])


@pytest.mark.parametrize("winerror", [5, 32])
def test_index_retry_publishes_the_latest_queue(tmp_path, monkeypatch, winerror):
    from scripts import render_index

    index = tmp_path / "INDEX.md"
    index.write_text("previous", encoding="utf-8")
    items = []
    monkeypatch.setattr(render_index, "INDEX", index)
    monkeypatch.setattr(render_index, "load_items", lambda: items)
    replace = Path.replace

    def busy_once(pending, target):
        assert target == index and index.read_text(encoding="utf-8") == "previous"
        if not items:
            items.append({"id": "TASK-0002", "type": "task", "status": "ready", "title_en": "New"})
            error = PermissionError("temporarily busy")
            error.winerror = winerror
            raise error
        assert pending.read_text(encoding="utf-8") == render_index.render(items)
        return replace(pending, target)

    monkeypatch.setattr(Path, "replace", busy_once)
    render_index.write_index()
    assert "TASK-0002" in index.read_text(encoding="utf-8")
    assert list(tmp_path.iterdir()) == [index]


@pytest.mark.parametrize("winerror", [None, 5, 32, 87])
def test_index_retry_preserves_the_previous_file_and_propagates_failure(tmp_path, monkeypatch, winerror):
    from scripts import render_index

    index = tmp_path / "INDEX.md"
    index.write_bytes(b"previous")
    monkeypatch.setattr(render_index, "INDEX", index)
    monkeypatch.setattr(render_index, "load_items", list)
    error = PermissionError("still busy")
    if winerror is not None:
        error.winerror = winerror
    attempts = 0

    def busy(pending, target):
        nonlocal attempts
        attempts += 1
        assert attempts <= 5
        raise error

    monkeypatch.setattr(Path, "replace", busy)
    with pytest.raises(PermissionError) as caught:
        render_index.write_index()
    assert caught.value is error
    assert attempts == (5 if winerror in (5, 32) else 1)
    assert index.read_bytes() == b"previous"
    assert list(tmp_path.iterdir()) == [index]


def test_work_items_and_index_are_consistent() -> None:
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "check_docs.py")], check=False, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stdout + result.stderr


def run(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-X", "utf8", *args], check=False, cwd=root, capture_output=True, encoding="utf-8"
    )


@pytest.fixture
def ledger(tmp_path: Path) -> Path:
    shutil.copytree(ROOT / "scripts", tmp_path / "scripts", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(ROOT / "docs/work/_template", tmp_path / "docs/work/_template")
    (tmp_path / "docs/history").mkdir()
    assert run(tmp_path, "scripts/render_index.py").returncode == 0
    return tmp_path / "docs/history"


def row(item_id: str, title: str = "summary") -> str:
    return f"| 2026-11-12 | {item_id} | task | {title} | [abc1234](/commit/abc1234) | details | — |\n"


def test_work_item_numbers_and_titles_survive_history(ledger: Path, tmp_path: Path) -> None:
    (ledger / "2026-11.md").write_text(row("TASK-0008", r"a \| b"), encoding="utf-8")
    args = ("--type", "task", "--title-en", "one | two")
    for command, expected in [
        (("scripts/new_work_item.py",), "TASK-0009"),
        (("-m", "scripts.new_work_item"), "TASK-0010"),
    ]:
        created = run(tmp_path, *command, *args)
        assert created.returncode == 0, created.stderr
        folder = Path(created.stdout.strip())
        assert folder.name == expected
        assert {p.name for p in folder.iterdir()} == {"meta.json", "en.md", "handoff.md"}
        meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        assert meta["title_en"] == "one | two" and not {"title_zh", "locales"} & meta.keys()
    assert run(tmp_path, "-m", "scripts.render_index").returncode == 0
    index = (tmp_path / "docs/work/INDEX.md").read_text(encoding="utf-8")
    assert r"[one \| two](TASK-0010/en.md)" in index
    assert "zh-CN" not in index
    result = run(tmp_path, "-m", "scripts.check_docs")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "2 work items, 1 archived" in result.stdout


@pytest.mark.parametrize("repeat_month", [False, True])
def test_history_rejects_duplicate_ids_within_and_across_months(ledger: Path, tmp_path: Path, repeat_month) -> None:
    (ledger / "2026-11.md").write_text(row("TASK-0001"), encoding="utf-8")
    target = ledger / ("2026-11.md" if repeat_month else "2026-12.md")
    with target.open("a", encoding="utf-8") as out:
        out.write(row("TASK-0001"))
    result = run(tmp_path, "scripts/check_docs.py")
    assert result.returncode == 1, result.stdout + result.stderr
    assert "duplicate archived id" in result.stdout


def test_archive_round_trip_preserves_one_english_row(ledger: Path, tmp_path: Path) -> None:
    shutil.copyfile(ROOT / "pyproject.toml", tmp_path / "pyproject.toml")
    created = run(tmp_path, "scripts/new_work_item.py", "--type", "task", "--title-en", "a | b\nc")
    assert created.returncode == 0, created.stderr
    path = tmp_path / "docs/work/TASK-0001/meta.json"
    meta = json.loads(path.read_text(encoding="utf-8"))
    meta.update(status="done", completed="2026-11-12", promoted=[])
    path.write_text(json.dumps(meta), encoding="utf-8")

    # Exercise the real writer and index rebuild in the fixture, without requiring a Git checkout.
    script = """from pathlib import Path
from scripts import archive_work_item as archive
assert archive.work.ROOT == Path.cwd()
archive.run_git = lambda command, *args: "a" * 40 if command == "rev-parse" else ""
archive.main()
"""
    saved = run(tmp_path, "-c", script, "--id", "TASK-0001")
    assert saved.returncode == 0, saved.stdout + saved.stderr
    assert r"a \| b c" in (ledger / "2026-11.md").read_text(encoding="utf-8")
    assert list(ledger.iterdir()) == [ledger / "2026-11.md"]
    result = run(tmp_path, "scripts/check_docs.py")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "0 work items, 1 archived" in result.stdout


@pytest.mark.parametrize(
    "malformed",
    [row("TASK-0001", "a | b"), row("TASK-0001").replace(" | details", ""), row("TASK-0001").rstrip() + "|"],
    ids=["extra", "missing", "empty-extra"],
)
def test_history_validates_the_column_count(ledger: Path, tmp_path: Path, malformed: str) -> None:
    path = ledger / "2026-11.md"
    path.write_text("Notes | Details\n\n" + malformed, encoding="utf-8")
    result = run(tmp_path, "scripts/check_docs.py")
    assert result.returncode == 1, result.stdout + result.stderr
    assert "2026-11.md:3: expected 7 columns" in result.stdout
    assert "Notes" not in result.stdout


@pytest.mark.parametrize(
    ("argument", "stored_id", "message"),
    [("./TASK-0001", "TASK-0001", "invalid work item ID"), ("TASK-0001", "TASK-0002", "meta.id")],
)
def test_archive_checks_identity_before_git_or_writes(
    ledger: Path, tmp_path: Path, argument: str, stored_id: str, message: str
) -> None:
    folder = tmp_path / "docs/work/TASK-0001"
    shutil.copytree(tmp_path / "docs/work/_template", folder)
    metadata = json.dumps({"id": stored_id, "status": "done", "completed": "2026-11-12"})
    path = folder / "meta.json"
    path.write_text(metadata, encoding="utf-8")
    script = """from unittest.mock import Mock
from scripts import archive_work_item as archive
archive.run_git = Mock(side_effect=AssertionError("unexpected Git command"))
archive.main()
"""
    result = run(tmp_path, "-c", script, "--id", argument)
    assert result.returncode == 1, result.stdout + result.stderr
    assert message in result.stderr
    assert path.read_text(encoding="utf-8") == metadata
    assert not list(ledger.iterdir())


def test_incomplete_folder_keeps_its_number_and_blocks_index_replacement(ledger: Path, tmp_path: Path) -> None:
    work = tmp_path / "docs/work"
    (work / "TASK-0007").mkdir()
    index = work / "INDEX.md"
    original = index.read_bytes()
    checked = run(tmp_path, "scripts/check_docs.py")
    assert checked.returncode == 1 and "TASK-0007" in checked.stdout and "meta.json" in checked.stdout
    created = run(tmp_path, "scripts/new_work_item.py", "--type", "task", "--title-en", "Work")
    assert created.returncode == 0, created.stderr
    assert Path(created.stdout.strip()).name == "TASK-0008"
    rendered = run(tmp_path, "scripts/render_index.py")
    assert rendered.returncode == 1 and "TASK-0007" in rendered.stderr
    assert index.read_bytes() == original


def test_archived_type_must_match_the_id(ledger: Path, tmp_path: Path) -> None:
    (ledger / "2026-11.md").write_text(row("TASK-0001").replace("| task |", "| bug |"), encoding="utf-8")
    result = run(tmp_path, "scripts/check_docs.py")
    assert result.returncode == 1, result.stdout + result.stderr
    assert "2026-11.md" in result.stdout and "TASK-0001" in result.stdout and "bug" in result.stdout


@pytest.mark.parametrize("defect", ["wrong-type", "incomplete-neighbour"])
def test_invalid_identity_fails_before_history_or_index_writes(ledger: Path, tmp_path: Path, defect: str) -> None:
    work = tmp_path / "docs/work"
    shutil.copyfile(ROOT / "pyproject.toml", tmp_path / "pyproject.toml")
    created = run(tmp_path, "scripts/new_work_item.py", "--type", "task", "--title-en", "Work")
    assert created.returncode == 0, created.stderr
    path = work / "TASK-0001/meta.json"
    meta = json.loads(path.read_text(encoding="utf-8"))
    meta.update(status="done", completed="2026-11-12", promoted=[])
    if defect == "wrong-type":
        meta["type"] = "bug"
        invalid = "TASK-0001"
    else:
        invalid = "TASK-0002"
        (work / invalid).mkdir()
    path.write_text(json.dumps(meta), encoding="utf-8")
    index = (work / "INDEX.md").read_bytes()
    script = """from scripts import archive_work_item as archive
archive.run_git = lambda command, *args: "a" * 40 if command == "rev-parse" else ""
archive.main()
"""
    result = run(tmp_path, "-c", script, "--id", "TASK-0001")
    assert result.returncode == 1 and invalid in result.stderr, result.stdout + result.stderr
    assert path.is_file() and not list(ledger.iterdir())
    assert (work / "INDEX.md").read_bytes() == index
    checked = run(tmp_path, "scripts/check_docs.py")
    assert checked.returncode == 1 and invalid in checked.stdout


def test_allocator_refuses_to_create_an_unrepresentable_id(ledger: Path, tmp_path: Path) -> None:
    (ledger / "2026-11.md").write_text(row("TASK-9999"), encoding="utf-8")
    result = run(tmp_path, "scripts/new_work_item.py", "--type", "task", "--title-en", "Work")
    assert result.returncode == 1 and "TASK" in result.stderr, result.stdout + result.stderr
    assert not list((tmp_path / "docs/work").glob("TASK-*"))


@pytest.mark.parametrize("stage", ["git", "render", "ledger", "reopen", "source", "write"])
def test_archiving_does_not_restore_a_stale_queue_after_git_checks(ledger: Path, tmp_path: Path, stage: str) -> None:
    shutil.copyfile(ROOT / "pyproject.toml", tmp_path / "pyproject.toml")
    result = run(tmp_path, "scripts/new_work_item.py", "--type", "task", "--title-en", "Work")
    assert result.returncode == 0, result.stderr
    path = tmp_path / "docs/work/TASK-0001/meta.json"
    meta = json.loads(path.read_text(encoding="utf-8"))
    meta.update(status="done", completed="2026-11-12", promoted=[])
    path.write_text(json.dumps(meta), encoding="utf-8")
    script = """import json, shutil, sys
from scripts import archive_work_item as archive, render_index

stage = sys.argv.pop(1)
def publish_task(folder):
    other = shutil.copytree(folder, folder.with_name("TASK-0002"))
    path = other / "meta.json"
    item = json.loads(path.read_text(encoding="utf-8"))
    item.update(id=other.name, status="draft", completed=None)
    path.write_text(json.dumps(item), encoding="utf-8")
    render_index.write_index()

def archive_commit(folder):
    if stage == "git":
        publish_task(folder)
    return "a" * 40

render = render_index.render
def interleaved_render(items):
    content = render(items)
    render_index.render = render
    folder = archive.work.WORK / "TASK-0001"
    if stage == "reopen":
        path = folder / "meta.json"
        item = json.loads(path.read_text(encoding="utf-8"))
        item.update(status="draft", completed=None)
        path.write_text(json.dumps(item), encoding="utf-8")
    else:
        publish_task(folder)
    return content

if stage in ("render", "reopen"):
    render_index.render = interleaved_render

append = archive.append_row
def append_row(*args, **kwargs):
    if stage == "write":
        raise OSError("ledger write failed")
    append(*args, **kwargs)
    if stage == "source":
        (archive.work.WORK / "TASK-0001" / "en.md").write_text("uncommitted change", encoding="utf-8")
    if stage == "ledger":
        publish_task(archive.work.WORK / "TASK-0001")

archive.archive_commit = archive_commit
archive.append_row = append_row
archive.main()
"""
    saved = run(tmp_path, "-c", script, stage, "--id", "TASK-0001")
    if stage in ("source", "write"):
        assert saved.returncode != 0
        assert path.exists()
        if stage == "source":
            assert path.with_name("en.md").read_text(encoding="utf-8") == "uncommitted change"
        assert not list(ledger.iterdir())
        return
    if stage == "reopen":
        assert saved.returncode == 1 and "changed" in saved.stderr, saved.stdout + saved.stderr
        assert json.loads(path.read_text(encoding="utf-8"))["status"] == "draft"
        assert not list(ledger.iterdir())
        return
    assert saved.returncode == 0, saved.stderr
    assert "TASK-0002" in (tmp_path / "docs/work/INDEX.md").read_text(encoding="utf-8")
    assert run(tmp_path, "scripts/check_docs.py").returncode == 0


@pytest.mark.parametrize("bad", [{"title_en": None}, {"pr": True}, {"completed": "2026-99-99"}])
def test_reject_invalid_publication_metadata(tmp_path, bad):
    from scripts.archive_work_item import completed_item

    folder = tmp_path / "TASK-0001"
    folder.mkdir()
    meta = {
        "status": "done",
        "type": "task",
        "id": folder.name,
        "completed": "2026-10-31",
        "title_en": "Work",
        "promoted": [],
    }
    (folder / "meta.json").write_text(json.dumps(meta | bad))
    for filename in ("en.md", "handoff.md"):
        (folder / filename).write_text("example")
    with pytest.raises(SystemExit):
        completed_item(folder)


def test_history_and_source_roll_back_when_navigation_publication_fails(checkout):
    folder = create(checkout)
    set_meta(folder, status="done", completed="2001-01-01", promoted=[])
    history = checkout / "docs/history"
    navigation = history / "README.md"
    navigation.write_text("<!-- months -->\n")
    commit_work(checkout)
    script = """from scripts import archive_work_item as archive
publish = archive._publish
def fail_navigation(pending, target, original):
    if target.name == "README.md":
        assert (target.parent / "2001-01.md").exists()
        raise OSError("navigation write failed")
    publish(pending, target, original)
archive._publish = fail_navigation
archive.main()
"""
    result = run(checkout, "-c", script, "--expired")
    assert result.returncode and "navigation write failed" in result.stderr
    assert folder.is_dir() and list(history.iterdir()) == [navigation]
    assert navigation.read_text() == "<!-- months -->\n"


def test_one_logical_table_row():
    from scripts.work_items import table_row

    assert table_row("one\rtwo\r\nthree\u2028four") == "| one two three four |"


@pytest.mark.parametrize(("age", "due"), [(-1, False), (0, False), (6, False), (7, True), (8, True)])
def test_retention_counts_completion_day_and_six_more(age, due):
    from scripts import work_items as work

    today = date(2028, 3, 1)
    meta = {"status": "done", "completed": (today - timedelta(days=age)).isoformat()}
    assert work.expired(meta, today) is due
    for status in ("ready", "draft", "blocked", "in-progress", "review", "archived"):
        assert not work.expired(meta | {"status": status}, today)


def git(root, *args):
    result = subprocess.run(
        ["git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid", *args],
        cwd=root,
        capture_output=True,
        encoding="utf-8",
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout.strip()


def create(root):
    result = run(root, "scripts/new_work_item.py", "--type", "task", "--title-en", "Work")
    assert result.returncode == 0, result.stderr
    return Path(result.stdout.strip())


def set_meta(folder, **fields):
    path = folder / "meta.json"
    meta = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps(meta | fields), encoding="utf-8")


def commit_work(root):
    assert run(root, "scripts/render_index.py").returncode == 0
    git(root, "add", "docs", "scripts/*.py", "pyproject.toml")
    git(root, "-c", "commit.gpgsign=false", "commit", "-qm", "record")
    return git(root, "rev-parse", "HEAD")


@pytest.fixture
def checkout(ledger):
    root = ledger.parents[1]
    git(root, "init", "-q")
    shutil.copyfile(ROOT / "pyproject.toml", root / "pyproject.toml")
    return root


def test_retention_command_prunes_only_expired_committed_records_and_reserves_ids(checkout):
    from scripts.work_items import today

    (checkout / "docs/history/README.md").write_text("Header\n<!-- months -->\n")
    pending, recent, expired = [create(checkout) for _ in range(3)]
    set_meta(pending, status="blocked", completed="2001-01-01")
    for folder, age in [(recent, 6), (expired, 7)]:
        set_meta(
            folder, status="done", completed=(today() - timedelta(days=age)).isoformat(), promoted=["pyproject.toml"]
        )
    head = commit_work(checkout)
    check = ("scripts/check_docs.py", "--check-retention")
    report = run(checkout, *check)
    assert report.returncode == 1 and expired.name in report.stdout and recent.name not in report.stdout
    assert run(checkout, "scripts/check_docs.py").returncode == 0
    refused = run(checkout, "scripts/archive_work_item.py", "--id", recent.name)
    assert refused.returncode and "retention" in refused.stderr
    prune = ("scripts/archive_work_item.py", "--expired")
    result = run(checkout, *prune)
    assert result.returncode == 0, result.stderr
    assert pending.is_dir() and recent.is_dir() and not expired.exists()
    assert run(checkout, *check, "--base", head).returncode == 0
    assert run(checkout, *prune).returncode == 0
    for monthly in (checkout / "docs/history").glob("20*.md"):
        assert monthly.read_text(encoding="utf-8").count("/commit/" + head) == 1
        guide = monthly.with_name("README.md")
        assert f"]({monthly.name})" in guide.read_text(encoding="utf-8")
    commit_work(checkout)
    clone = checkout / "shallow"
    git(checkout, "clone", "-q", "--depth=1", checkout.as_uri(), str(clone))
    assert git(clone, "rev-parse", "--is-shallow-repository") == "true"
    assert create(clone).name == "TASK-0004"


def test_concurrent_worktrees_reserve_ids_even_if_first_writer_drops_files(checkout):
    commit_work(checkout)
    siblings = [checkout / f"space {i}" for i in range(3)]
    for sibling in siblings:
        git(checkout, "worktree", "add", "--detach", str(sibling))
    (checkout / "docs/work/TASK-0008").mkdir()
    with ThreadPoolExecutor(max_workers=3) as pool:
        folders = list(pool.map(create, siblings))
    assert {p.name for p in folders} == {"TASK-0009", "TASK-0010", "TASK-0011"}
    for folder in folders:
        folder.rename(folder.with_name("_discarded"))
    assert create(checkout).name == "TASK-0012"


def test_old_checkout_observes_fetched_main_even_without_live_worktree(checkout):
    old = commit_work(checkout)
    git(checkout, "switch", "--detach")
    (checkout / "docs/history/2026-11.md").write_text(row("TASK-0032"), encoding="utf-8")
    git(checkout, "update-ref", "refs/remotes/origin/main", commit_work(checkout))
    git(checkout, "switch", "--detach", old)
    assert create(checkout).name == "TASK-0033"


@pytest.mark.parametrize("winerror", [5, 32])
def test_retirement_retries_busy_month_without_duplicating_rows(checkout, winerror):
    folder = create(checkout)
    set_meta(folder, status="done", completed="2001-01-01", promoted=[])
    commit_work(checkout)
    script = f"""from pathlib import Path
from scripts import archive_work_item
replace = Path.replace
attempts = []
def busy(self, target):
    if target.name == '2001-01.md':
        attempts.append(target)
        if len(attempts) == 1:
            error = PermissionError('locked')
            error.winerror = {winerror}
            raise error
    return replace(self, target)
Path.replace = busy
archive_work_item.main()
assert len(attempts) == 2
"""
    result = run(checkout, "-c", script, "--expired")
    assert result.returncode == 0, result.stderr
    assert not folder.exists()
    assert (checkout / "docs/history/2001-01.md").read_text(encoding="utf-8").count("| TASK-0001 |") == 1


@pytest.mark.parametrize("promoted", [None, ["docs/work/TASK-0001/en.md"], ["missing"], ["../outside"]])
def test_incomplete_promotion_blocks_retirement(checkout, promoted):
    folder = create(checkout)
    set_meta(folder, status="done", completed="2001-01-01", promoted=promoted)
    commit_work(checkout)
    report = run(checkout, "scripts/check_docs.py")
    assert report.returncode and "promoted" in report.stdout
    result = run(checkout, "scripts/archive_work_item.py", "--expired")
    assert result.returncode and "promoted" in result.stderr
    assert folder.is_dir()


@pytest.mark.parametrize("changed", ["en.md", "extra.txt", "ignored.txt"])
def test_prune_refuses_uncommitted_and_ignored_material(checkout, changed):
    folder = create(checkout)
    set_meta(folder, status="done", completed="2001-01-01", promoted=[])
    commit_work(checkout)
    (checkout / ".gitignore").write_text("ignored.txt\n")
    (folder / changed).write_text("local notes")
    result = run(checkout, "scripts/archive_work_item.py", "--expired")
    assert result.returncode and "commit" in result.stderr
    assert (folder / changed).read_text() == "local notes"


@pytest.mark.parametrize("retired", [True, False])
def test_review_comparison_detects_lost_and_reused_claims(checkout, retired):
    path = checkout / "docs/history"
    if retired:
        (path / "2026-11.md").write_text(row("TASK-0001"), encoding="utf-8")
    else:
        create(checkout)
    base = commit_work(checkout)
    if retired:
        for monthly in path.glob("*.md"):
            monthly.unlink()
        create(checkout)
    else:
        (checkout / "docs/work/TASK-0001").rename(checkout / "_moved")
    assert run(checkout, "scripts/render_index.py").returncode == 0
    result = run(checkout, "scripts/check_docs.py", "--base", base)
    assert result.returncode == 1 and "TASK-0001" in result.stdout, result.stderr


def test_retention_blocks_incoming_links_but_accepts_fixed_references(checkout):
    old, active = create(checkout), create(checkout)
    set_meta(old, status="done", completed="2001-01-01", promoted=[])
    commit_work(checkout)
    guide = checkout / "README.md"
    guide.write_text("[contract](docs/work/TASK-0001/en.md#outcome)")
    assert "permanent commit" in run(checkout, "scripts/check_docs.py").stdout
    prune = ("scripts/archive_work_item.py", "--expired")
    assert "permanent commit" in run(checkout, *prune).stderr and old.is_dir()
    guide.write_text("[old](https://example.invalid/tree/rev/docs/work/TASK-0001/en.md)")
    (active / "en.md").write_text("[details](../TASK-0001/en.md)")
    assert "TASK-0002" in run(checkout, *prune).stderr and old.is_dir()
    (active / "en.md").write_text("Refer to TASK-0001")
    assert run(checkout, *prune).returncode == 0 and not old.exists()


def test_missing_promotion_key_cannot_bypass_review(checkout):
    folder = create(checkout)
    set_meta(folder, status="done", completed="2001-01-01")
    path = folder / "meta.json"
    meta = json.loads(path.read_text(encoding="utf-8"))
    del meta["promoted"]
    path.write_text(json.dumps(meta), encoding="utf-8")
    commit_work(checkout)
    report = run(checkout, "scripts/check_docs.py")
    prune = run(checkout, "scripts/archive_work_item.py", "--expired")
    assert report.returncode and "promoted" in report.stdout
    assert prune.returncode and "promoted" in prune.stderr and folder.exists()
