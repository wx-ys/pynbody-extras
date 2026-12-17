"""SQLite file policy for the high-level Database, independent of schema creation."""

from __future__ import annotations

import os
import sqlite3
import warnings
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from typing import TYPE_CHECKING, NamedTuple

from sqlalchemy import event

if TYPE_CHECKING:
    from sqlalchemy.engine import Connection, Engine


class CheckpointResult(NamedTuple):
    """SQLite checkpoint counters. A passive checkpoint can leave frames even when busy is zero."""

    busy: int
    log_frames: int
    checkpointed_frames: int


def driver_for(connection: Connection) -> sqlite3.Connection:
    driver = connection.connection.driver_connection
    if not isinstance(driver, sqlite3.Connection):
        raise RuntimeError("Database requires an open SQLite connection")
    return driver


def validate_options(journal: str | None, pages: int | None, *, read_only: bool) -> None:
    if journal is not None and (not isinstance(journal, str) or journal.lower() not in ("wal", "delete")):
        raise ValueError("journal_mode must be 'wal', 'delete' or None")
    if pages is not None and (type(pages) is not int or not 0 <= pages <= 2**31 - 1):
        raise ValueError("wal_autocheckpoint must be a nonnegative 32-bit integer")
    if read_only and (journal is not None or pages is not None):
        raise PermissionError("cannot set journal options on a read-only database")


def configure(engine: Engine, pages: int | None) -> None:
    """Set connection-local values before SQLAlchemy starts any transaction."""

    @event.listens_for(engine, "connect")
    def options(driver: sqlite3.Connection, _record: object) -> None:
        driver.execute("PRAGMA synchronous=FULL")
        if pages is not None:
            driver.execute(f"PRAGMA wal_autocheckpoint={pages}")


def open_journal(driver: sqlite3.Connection, requested: str | None) -> None:
    """Choose the persistent mode once at writable open, outside schema transactions."""
    statement = {None: "PRAGMA journal_mode", "delete": "PRAGMA journal_mode=DELETE", "wal": "PRAGMA journal_mode=WAL"}
    journal = requested.lower() if requested is not None else None
    # Simultaneous first opens can both read a rollback header and try to
    # upgrade it. SQLite can return BUSY without calling its busy handler.
    deadline = monotonic() + 5
    while True:
        try:
            mode = driver.execute(statement[journal]).fetchone()[0]
            break
        except sqlite3.OperationalError as exc:
            code = getattr(exc, "sqlite_errorcode", 0)
            if (code & 0xFF) != sqlite3.SQLITE_BUSY or monotonic() >= deadline:
                raise
            sleep(0.01)
    if journal is not None and mode != journal:
        raise RuntimeError(f"SQLite returned journal mode {mode!r} instead of {journal!r}")
    version = sqlite3.sqlite_version_info
    patched = (
        version >= (3, 51, 3)
        or (version[:2] == (3, 50) and version[2] >= 7)
        or (version[:2] == (3, 44) and version[2] >= 6)
    )
    if mode == "wal" and not patched:
        warnings.warn(
            f"SQLite {sqlite3.sqlite_version} may have the WAL-reset bug. Use SQLite 3.51.3 or a patched build "
            "before concurrent writes and checkpoints. See https://sqlite.org/wal.html#walreset",
            RuntimeWarning,
            stacklevel=2,
        )


def checkpoint(driver: sqlite3.Connection, mode: str) -> CheckpointResult:
    statements = {
        "passive": "PRAGMA wal_checkpoint(PASSIVE)",
        "full": "PRAGMA wal_checkpoint(FULL)",
        "restart": "PRAGMA wal_checkpoint(RESTART)",
        "truncate": "PRAGMA wal_checkpoint(TRUNCATE)",
    }
    if not isinstance(mode, str) or mode.lower() not in statements:
        raise ValueError("checkpoint mode must be passive, full, restart or truncate")
    if driver.execute("PRAGMA journal_mode").fetchone()[0] != "wal":
        raise ValueError("checkpoint requires a WAL database")
    return CheckpointResult(*driver.execute(statements[mode.lower()]).fetchone())


def backup(driver: sqlite3.Connection, source: Path, target: Path) -> Path:
    """Publish a standalone snapshot with no intermediate destination or overwrite."""
    # SQLite also treats existing sidecars next to a new file as part of its state.
    for suffix in ("", "-wal", "-shm", "-journal"):
        if os.path.lexists(str(target) + suffix):
            raise FileExistsError(str(target) + suffix)
        if target.resolve() == Path(str(source.resolve()) + suffix):
            raise ValueError("backup cannot replace a database or its journal files")
    with TemporaryDirectory(dir=target.parent) as directory:
        snapshot = Path(directory) / "snapshot.sqlite"
        with closing(sqlite3.connect(snapshot)) as dest:
            dest.execute("PRAGMA synchronous=FULL")
            # The driver retries SQLITE_BUSY and SQLITE_LOCKED indefinitely.
            # Bound stalls while allowing large copies to keep making progress.
            deadline = monotonic() + 5

            def progress(status: int, remaining: int, total: int) -> None:
                nonlocal deadline
                if (status & 0xFF) not in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
                    deadline = monotonic() + 5
                elif monotonic() >= deadline:
                    raise TimeoutError("SQLite backup blocked for five seconds")

            driver.backup(dest, pages=256, progress=progress, sleep=0.05)
            if dest.execute("PRAGMA journal_mode=DELETE").fetchone()[0] != "delete":
                raise RuntimeError("could not make backup independent of WAL files")
        # Same filesystem. Fail if another process has already published here.
        if os.name == "nt":
            os.rename(snapshot, target)
        else:
            os.link(snapshot, target)
    return target
