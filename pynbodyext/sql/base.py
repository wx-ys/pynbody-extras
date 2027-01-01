"""SQL extension points. Callers own every transaction and its lifetime."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pathlib import Path

    from sqlalchemy import URL, Connection, Engine, Insert, MetaData, Table


class SQLBackend(ABC):
    """Define the dialect policy shared by connections of a SQLAlchemy engine.

    Attributes
    ----------
    dialect : str
        SQLAlchemy dialect name implemented by this backend, such as sqlite.

    See Also
    --------
    backend_for : Resolve a policy on the active bind.
    open_database : Build an engine with an optional local policy.

    Notes
    -----
    Subclass this abstract base to provide engine configuration, registration locking,
    consistent read snapshots, bind limits and conflict handling. Callers own commits and
    rollbacks. Publish a result pointer in the transaction writing its immutable version.
    Keep connection-specific state off the shared backend.

    Examples
    --------
    >>> from pynbodyext.sql import SQLBackend, SQLiteBackend
    >>> policy = SQLiteBackend()
    >>> assert isinstance(policy, SQLBackend) and policy.dialect == "sqlite"
    """

    dialect: str

    @abstractmethod
    def open_engine(
        self, url: URL, *, read_only: bool, journal_mode: str | None, wal_autocheckpoint: int | None
    ) -> tuple[Engine, Path | None]:
        """Create a Database-owned engine.

        Enforce read_only on every connection.
        """

    def prepare_database(self, connection: Connection, journal_mode: str | None) -> None:
        """Apply writable Database policy before DDL, if required."""
        return None

    def configure_repository(self, engine: Engine) -> None:
        """Enable relational constraints, including on caller-owned engines."""
        return None

    def _prepare_record_stream(self, connection: Connection) -> None:
        """Prepare a newly checked-out connection for one ordered result cursor."""
        return None

    def _prepare_result_write(self, connection: Connection) -> None:
        """Require a transaction on this checkout without changing the caller's engine."""
        if getattr(connection.connection.driver_connection, "autocommit", False) is True:
            connection.execution_options(isolation_level=connection.default_isolation_level)

    def create_tables(self, connection: Connection, *schemas: MetaData) -> None:
        """Initialize missing tables in dependency order under a writer reservation."""
        self.begin_registration(connection)
        for schema in schemas:
            schema.create_all(connection)

    @abstractmethod
    def begin_registration(self, connection: Connection) -> None:
        """Serialize metadata registration before checking for an existing row."""

    @abstractmethod
    def begin_snapshot(self, connection: Connection) -> None:
        """Make all subsequent reads see a consistent snapshot."""

    @abstractmethod
    def bind_limit(self, connection: Connection) -> int:
        """Maximum number of bound parameters for one statement."""

    @abstractmethod
    def insert_once(self, target: Any) -> Insert:
        """Build an INSERT that leaves existing rows untouched on a uniqueness conflict."""

    @abstractmethod
    def replace_pointer(self, connection: Connection, table: Table, key: str, version_id: str) -> None:
        """Publish the version atomically with its payload."""


class OnConflictBackend(SQLBackend):
    """Shared SQLAlchemy DML for dialects supporting INSERT ... ON CONFLICT."""

    @staticmethod
    @abstractmethod
    def insert(target: Any, /) -> Any:
        """Return the dialect's insert builder."""

    def insert_once(self, target: Any) -> Insert:
        """Build an insert statement that leaves existing rows unchanged on conflict."""
        return self.insert(target).on_conflict_do_nothing()

    def replace_pointer(self, connection: Connection, table: Table, key: str, version_id: str) -> None:
        """Insert or update a record's current version pointer in the caller's transaction."""
        stmt = self.insert(table).values(record_key=key, version_id=version_id)
        connection.execute(
            stmt.on_conflict_do_update(
                index_elements=[table.c.record_key], set_={"version_id": stmt.excluded.version_id}
            )
        )
