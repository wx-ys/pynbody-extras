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

from sqlalchemy import URL, create_engine, event, inspect
from sqlalchemy.dialects.sqlite import insert

from .base import OnConflictBackend

if TYPE_CHECKING:
    from sqlalchemy import MetaData
    from sqlalchemy.engine import Connection, Engine


class CheckpointResult(NamedTuple):
    """Report the SQLite status and frame counts for one WAL checkpoint.

    Attributes
    ----------
    busy : int
        SQLite busy indicator for the checkpoint request.
    log_frames : int
        Frames reported in the write-ahead log.
    checkpointed_frames : int
        Frames reported as copied into the database file.

    See Also
    --------
    SQLiteFile.checkpoint : Request a checkpoint on a WAL database.

    Notes
    -----
    A passive checkpoint can leave frames pending even when busy is zero. Compare the two
    frame counters before concluding that the log has been drained. They measure frames, not
    bytes.

    Examples
    --------
    >>> from pynbodyext.sql import CheckpointResult
    >>> counters = CheckpointResult(0, 12, 8)
    >>> assert counters.busy == 0 and counters.log_frames - counters.checkpointed_frames == 4
    """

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


def _foreign_keys(connection: sqlite3.Connection, _record: object, _proxy: object) -> None:
    connection.execute("PRAGMA foreign_keys=ON").close()


class SQLiteBackend(OnConflictBackend):
    """Apply SQLite connection, registration and snapshot policies to a database engine.

    See Also
    --------
    open_database : Choose a backend and configure the connection.
    PostgreSQLBackend : Compare server-side transaction semantics.

    Notes
    -----
    Registration can acquire a writer reservation with BEGIN IMMEDIATE.
    A read snapshot uses BEGIN when necessary. Respect existing transactions.
    Enabling WAL changes file-level behavior and requires writable sidecars.

    Examples
    --------
    >>> from pynbodyext.sql import SQLiteBackend
    >>> SQLiteBackend().dialect
    'sqlite'
    """
    dialect = "sqlite"
    insert = staticmethod(insert)

    def open_engine(
        self, url: URL, *, read_only: bool, journal_mode: str | None, wal_autocheckpoint: int | None
    ) -> tuple[Engine, Path | None]:
        """Open a local SQLite engine and return its absolute file path or None for memory storage."""
        validate_options(journal_mode, wal_autocheckpoint, read_only=read_only)
        if url.host or url.username or url.password or url.port or url.query.get("uri"):
            raise ValueError("use a local SQLite path or a non-URI SQLite URL")
        path = Path(url.database).absolute() if url.database and url.database != ":memory:" else None
        if read_only:
            if path is None or not path.is_file():
                raise FileNotFoundError(path)
            url = url.set(database=path.as_uri()).update_query_dict({"mode": "ro", "uri": "true"})
        elif path is not None:
            url = url.set(database=str(path))
        engine = create_engine(url)
        configure(engine, wal_autocheckpoint)
        return engine, path

    def configure_repository(self, engine: Engine) -> None:
        """Enable foreign-key enforcement whenever the pool checks out a SQLite connection."""
        if not event.contains(engine, "checkout", _foreign_keys):
            event.listen(engine, "checkout", _foreign_keys)

    def prepare_database(self, connection: Connection, journal_mode: str | None) -> None:
        """Apply or inspect the database journal mode before schema initialization."""
        open_journal(driver_for(connection), journal_mode)

    def _prepare_result_write(self, connection: Connection) -> None:
        driver = driver_for(connection)
        if getattr(driver, "autocommit", None) is True:
            raise ValueError("SQLite driver autocommit=True cannot publish a result transactionally")
        if driver.isolation_level is None:
            # SQLite's legacy driver otherwise commits each statement. The
            # pool restores the engine's isolation level when this checkout ends.
            connection.execution_options(isolation_level="SERIALIZABLE")

    def begin_registration(self, connection: Connection) -> None:
        """Start an immediate write transaction unless the SQLite driver already has a transaction."""
        if not driver_for(connection).in_transaction:
            connection.exec_driver_sql("BEGIN IMMEDIATE")

    def begin_snapshot(self, connection: Connection) -> None:
        """Start a deferred read transaction if the SQLite driver has no active transaction."""
        if not driver_for(connection).in_transaction:
            connection.exec_driver_sql("BEGIN")

    def bind_limit(self, connection: Connection) -> int:
        """Read the active SQLite connection's limit on numbered SQL parameters."""
        return driver_for(connection).getlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER)

    def create_tables(self, connection: Connection, *schemas: MetaData) -> None:
        # Avoid taking a writer lock for a normal reopen. If anything is
        # missing, create_all checks again after we acquire the lock, since
        # another opener may have finished building the schema meanwhile.
        """Check for missing schema tables before reserving a SQLite write transaction for creation."""
        inspector = inspect(connection)
        if not connection.get_execution_options().get("schema_translate_map"):
            existing = set(inspector.get_table_names())
            if all(schema.tables.keys() <= existing for schema in schemas):
                return
        # Use the dialect's own lookup for attached databases, views and
        # names that differ only in case before requesting a write lock.
        if all(
            inspector.has_table(table.name, schema=connection.schema_for_object(table))
            for schema in schemas
            for table in schema.tables.values()
        ):
            return

        # Legacy sqlite3 only begins automatically for DML. Respect a
        # caller-supplied BEGIN hook or an explicitly autocommitting driver.
        driver = connection.connection.driver_connection
        if (
            isinstance(driver, sqlite3.Connection)
            and not driver.in_transaction
            and driver.isolation_level is not None
            and getattr(driver, "autocommit", None) is not True
        ):
            connection.exec_driver_sql("BEGIN IMMEDIATE")
        for schema in schemas:
            schema.create_all(connection)


class SQLiteFile:
    """Inspect and maintain a file-backed SQLite database through an existing engine.

    Parameters
    ----------
    engine : Engine
        Open SQLite engine for the source file.
    path : Path
        File path associated with the engine. A missing path or another dialect raises
        NotImplementedError.

    Returns
    -------
    SQLiteFile
        Adapter exposing journal settings, WAL size in bytes, checkpoints and backup.

    See Also
    --------
    open_database : Get a matching engine and path.
    CheckpointResult : Inspect the progress of a WAL checkpoint.

    Notes
    -----
    The caller manages engine lifetime and permissions. Checkpoints require WAL mode. A
    backup creates a standalone file at a new destination and rejects existing sidecars.
    Reading connection settings can open the file.

    Examples
    --------
    Use a writable empty directory folder (a Path).

    >>> from pynbodyext.sql import SQLiteFile, open_database
    >>> engine, path = open_database(folder / "example.sqlite", read_only=False,
    ...     journal_mode=None, wal_autocheckpoint=60, backend=None)
    >>> file = SQLiteFile(engine, path)
    >>> assert file.wal_autocheckpoint == 60 and file.synchronous == "FULL"
    >>> engine.dispose()
    """

    def __init__(self, engine: Engine, path: Path | None) -> None:
        if path is None or engine.dialect.name != "sqlite":
            raise NotImplementedError("this operation requires a file-backed SQLite database")
        self.engine = engine
        self.path = path

    @property
    def journal_mode(self) -> str:
        """Read the journal mode reported by the active SQLite connection."""
        with self.engine.connect() as conn:
            return str(conn.exec_driver_sql("PRAGMA journal_mode").scalar_one())

    @property
    def synchronous(self) -> str:
        """Return the connection's SQLite synchronization level as OFF, NORMAL, FULL or EXTRA."""
        with self.engine.connect() as conn:
            level = conn.exec_driver_sql("PRAGMA synchronous").scalar_one()
            return ("OFF", "NORMAL", "FULL", "EXTRA")[level]

    @property
    def wal_autocheckpoint(self) -> int:
        """Return the automatic WAL checkpoint threshold in pages for this connection."""
        with self.engine.connect() as conn:
            return int(conn.exec_driver_sql("PRAGMA wal_autocheckpoint").scalar_one())

    @property
    def wal_size_bytes(self) -> int:
        """Return the current WAL file size in bytes or zero if the file is absent."""
        try:
            return Path(str(self.path.resolve()) + "-wal").stat().st_size
        except FileNotFoundError:
            return 0

    def checkpoint(self, mode: str) -> CheckpointResult:
        """Run the requested WAL checkpoint and return the busy status and page counts."""
        with self.engine.connect() as conn:
            return checkpoint(driver_for(conn), mode)

    def backup(self, target: Path) -> Path:
        """Publish a standalone SQLite backup at a new target without overwriting existing files."""
        with self.engine.connect() as conn:
            return backup(driver_for(conn), self.path, target)
