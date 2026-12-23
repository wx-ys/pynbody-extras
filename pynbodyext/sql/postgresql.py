"""PostgreSQL transaction policy. The driver is loaded when opening the engine."""

from __future__ import annotations

from typing import TYPE_CHECKING

from sqlalchemy import create_engine, event
from sqlalchemy.dialects.postgresql import insert

from .base import OnConflictBackend

if TYPE_CHECKING:
    from sqlalchemy import URL, Connection, Engine


class PostgreSQLBackend(OnConflictBackend):
    """Configure PostgreSQL connections and repeatable-read snapshots.

    See Also
    --------
    open_database : Open the SQLAlchemy engine for a PostgreSQL target.
    SQLiteBackend : Apply file-backed transaction policies.

    Notes
    -----
    Normal work starts at READ COMMITTED on engines opened here.
    A snapshot sets REPEATABLE READ before the first query so multiple
    reads see the same committed state. The server database must exist.

    Examples
    --------
    >>> from pynbodyext.sql import PostgreSQLBackend
    >>> PostgreSQLBackend().dialect
    'postgresql'
    """
    dialect = "postgresql"
    insert = staticmethod(insert)

    def open_engine(
        self, url: URL, *, read_only: bool, journal_mode: str | None, wal_autocheckpoint: int | None
    ) -> tuple[Engine, None]:
        """Open a read-committed PostgreSQL engine and enforce read-only transactions when requested."""
        if journal_mode is not None or wal_autocheckpoint is not None:
            raise ValueError("journal_mode and wal_autocheckpoint require SQLite")
        engine = create_engine(url, isolation_level="READ COMMITTED")
        if read_only:

            @event.listens_for(engine, "begin")
            def readonly(connection: Connection) -> None:
                connection.exec_driver_sql("SET TRANSACTION READ ONLY")

        return engine, None

    def _prepare_record_stream(self, connection: Connection) -> None:
        # PostgreSQL named cursors need a transaction. Check the driver's actual
        # mode because create_engine() can set it outside the execution options.
        driver = connection.connection.driver_connection
        if getattr(driver, "autocommit", False):
            # SQLAlchemy resets this connection's isolation level on pool return.
            connection.execution_options(isolation_level=connection.default_isolation_level or "READ COMMITTED")

    def begin_registration(self, connection: Connection) -> None:
        # A transaction-scoped lock serializes check-then-insert for each schema.
        # At READ COMMITTED a waiter sees the previous writer's changes after acquisition.
        """Acquire a transaction-scoped advisory lock for registration in the current schema."""
        connection.exec_driver_sql("SELECT pg_advisory_xact_lock(hashtext('pynbodyext'), hashtext(current_schema()))")

    def begin_snapshot(self, connection: Connection) -> None:
        """Set the current transaction to repeatable read for consistent queries across pages."""
        connection.exec_driver_sql("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ")

    def bind_limit(self, connection: Connection) -> int:
        """Return the PostgreSQL backend's limit of 65,535 bind parameters per statement."""
        return 65535
