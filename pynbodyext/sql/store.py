"""SQLAlchemy-backed :class:`ResultStore` adapter (tangos-like relational store).

Implements the six abstract primitives from
:mod:`~pynbodyext.calculate.store.base` against a SQLAlchemy relational
database.  The full codec-encoded :class:`ResultRecord` is stored as a JSON
payload in a single column; the simulation and calculator identities are
additionally promoted to indexed columns so the store can be listed and filtered
by simulation. A separate current-cache table points to immutable version rows.
Each save appends a version and replaces the cache pointer in one transaction;
invalidation deletes only the pointer. No historical garbage collection is provided.

Import this optional layer only when an SQL database is needed.
"""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from threading import RLock
from typing import TYPE_CHECKING, Any
from weakref import WeakKeyDictionary

from sqlalchemy import URL, Column, Engine, Float, Integer, MetaData, String, Table, Text
from sqlalchemy.pool import SingletonThreadPool, StaticPool

from pynbodyext.calculate.store.base import (
    RecordRef,
    ResultRecord,
    ResultStore,
    SignatureMismatchError,
    _record_key,
)
from pynbodyext.calculate.store.identity import sim_identity_key

from . import publication
from .backends import backend_for, standalone_engine
from .types import IDENTITY_TEXT

if TYPE_CHECKING:
    from collections.abc import Iterator

    from sqlalchemy import Connection, Select
    from sqlalchemy.sql.selectable import Join

    from pynbodyext.calculate.result.result import Result
    from pynbodyext.calculate.result.signature import CalculatorSignature

_DATABASE_PREFIX = "pynbodyext_"


_active_pools: ContextVar[tuple[Any, ...]] = ContextVar("active_result_pools", default=())
_pool_locks: WeakKeyDictionary[StaticPool, RLock] = WeakKeyDictionary()
_pool_registry_lock = RLock()


def _static_pool_lock(pool: StaticPool) -> RLock:
    """All sibling engines backed by the same SQLite connection share one lock."""
    with _pool_registry_lock:
        return _pool_locks.setdefault(pool, RLock())


class SQLAlchemyResultStore(ResultStore):
    """A :class:`ResultStore` persisted as SQLAlchemy relational rows.

    Parameters
    ----------
    url_or_engine : str | URL | Engine
        A SQLAlchemy database URL (e.g. ``"sqlite:///results.sqlite"``) or an
        already-constructed :class:`~sqlalchemy.engine.Engine`.
    codec : ValueCodec | None
        Value codec used to encode/decode result values (defaults to a shared
        :class:`ValueCodec`).
    create : bool, default: True
        Create ``result_versions`` and ``stored_results`` tables if absent.
    table_prefix : str, default: ``"pynbodyext_"``
        Prefix prepended to both table names, to avoid clashing with other tables
        in the same database.

    Returns
    -------
    SQLAlchemyResultStore
        Store supporting current cache lookups and retrieval by immutable
        version. The caller retains ownership of an engine it supplies.

    See Also
    --------
    pynbodyext.orm.AnalysisRepository : Associate recorded runs with stored versions.
    pynbodyext.Database : Manage the metadata and payload store together.

    Notes
    -----
    A write publishes its version and updates the current pointer in one
    transaction. Keep the pinned RecordRef returned by store for a historical
    lookup. The same database and table prefix must be accessible on reopen.
    An in-memory SQLite engine is useful for isolated calculations only.

    Examples
    --------
    >>> import pynbody
    >>> from pynbodyext.properties import ParamSum
    >>> from pynbodyext.sql import SQLAlchemyResultStore
    >>> sim = pynbody.new(2)
    >>> sim["mass"] = [2., 4.]
    >>> calc = ParamSum("mass")
    >>> store = SQLAlchemyResultStore("sqlite://")
    >>> ref = store.store(calc.run(sim), sim_signature=("sim", "demo"),
    ...                   calculator_signature=calc.to_signature())
    >>> assert ref.version_id is not None and float(store.fetch(ref).value) == 6
    >>> store.engine.dispose()
    """

    def __init__(
        self,
        url_or_engine: str | URL | Engine,
        *,
        codec: Any = None,
        create: bool = True,
        table_prefix: str = _DATABASE_PREFIX,
    ) -> None:
        super().__init__(codec)

        self.engine = standalone_engine(url_or_engine)
        self._backend = backend_for(self.engine)
        # SQLite resolves identifiers case-insensitively for ASCII even when quoted.
        sqlite = self.engine.dialect.name == "sqlite" and table_prefix.isascii()
        self._database_prefix = (table_prefix.lower() if sqlite else table_prefix) == _DATABASE_PREFIX

        self.metadata = MetaData()
        self._versions = Table(
            table_prefix + "result_versions",
            self.metadata,
            Column("id", Integer, primary_key=True),
            Column("version_id", String(36), unique=True, nullable=False, index=True),
            Column("record_key", IDENTITY_TEXT, nullable=False, index=True),
            Column("sim_signature", IDENTITY_TEXT, nullable=False, index=True),
            Column("calculator_signature_hash", String(64), nullable=False, index=True),
            Column("record_json", Text, nullable=False),
            Column("created_at", Float, nullable=False),
        )
        self._table = Table(
            table_prefix + "stored_results",
            self.metadata,
            Column("record_key", IDENTITY_TEXT, primary_key=True),
            Column("version_id", String(36), nullable=False),
        )
        if create:
            with self._connection() as connection, connection.begin():
                self._backend.create_tables(connection, self.metadata)

    @contextmanager
    def _connection(self, *, writing: bool = False) -> Iterator[Connection]:
        """Prevent a nested checkout from rolling back a shared SQLite connection."""
        pool = self.engine.pool
        token = None
        shared = self.engine.dialect.name == "sqlite" and isinstance(pool, (SingletonThreadPool, StaticPool))
        if shared:
            active = _active_pools.get()
            if pool in active:
                raise RuntimeError("reentrant result access would share the active SQLite connection")
            token = _active_pools.set((*active, pool))
        try:
            guard = _static_pool_lock(pool) if shared and isinstance(pool, StaticPool) else nullcontext()
            with guard, self.engine.connect() as conn:
                if writing:
                    self._backend._prepare_result_write(conn)
                yield conn
        finally:
            if token is not None:
                _active_pools.reset(token)

    @property
    def versions_table(self) -> Table:
        """Immutable version rows for metadata queries on the caller's connection."""
        return self._versions

    @property
    def pointers_table(self) -> Table:
        """Current cache addresses for metadata queries, including dangling-pointer checks."""
        return self._table

    def current_versions(self) -> Join:
        """Join the version history to its current cache pointers without reading payloads."""
        return self._versions.join(self._table, self._versions.c.version_id == self._table.c.version_id)

    def pending_operation(self, ref: RecordRef) -> str | None:
        """Return the managed operation awaiting confirmation of this pinned version, if any."""
        if ref.version_id is None:
            raise ValueError("publication checks require a pinned receipt")
        if not self._database_prefix:
            return None
        with self._connection() as conn:
            return publication.pending_operation(conn, ref)

    def fetch(self, ref: RecordRef) -> Result:
        """Inspect a pinned version, flagging unconfirmed payloads, or read a confirmed current result."""
        result = super().fetch(ref)
        if ref.version_id is not None:
            result._pending_operation = self.pending_operation(ref)
        return result

    def store(
        self,
        result: Result,
        *,
        sim_signature: tuple[Any, ...],
        calculator_signature: CalculatorSignature,
        pretty_key: str | None = None,
    ) -> RecordRef:
        """Check the original receipt before copying a result into the shared store."""
        source = result._source_ref or result.store_ref
        if source is not None and source.version_id is not None and self.pending_operation(source) is not None:
            raise ValueError("cannot save a result with a pending publication")
        return super().store(
            result, sim_signature=sim_signature, calculator_signature=calculator_signature, pretty_key=pretty_key
        )

    def _put(self, record: ResultRecord) -> RecordRef:
        # Save the immutable version and replace the current cache pointer in
        # one transaction. Failure at either step leaves no partial save.
        key = _record_key(record.sim_signature, record.calculator_signature_hash)
        encoded = record.to_json()
        with self._connection(writing=True) as conn, conn.begin():
            conn.execute(
                self._versions.insert().values(
                    version_id=record.version_id,
                    record_key=key,
                    sim_signature=sim_identity_key(record.sim_signature),
                    calculator_signature_hash=record.calculator_signature_hash,
                    record_json=encoded,
                    created_at=record.created_at,
                )
            )
            self._backend.replace_pointer(conn, self._table, key, record.version_id)
        return record.ref

    @staticmethod
    def _decode_row(row: Any) -> ResultRecord | None:
        if row is None:
            return None
        record = ResultRecord.from_json(row["record_json"])
        if (
            record.version_id != row["version_id"]
            or record.ref.cache_key != row["record_key"]
            or record.calculator_signature_hash != row["calculator_signature_hash"]
            or sim_identity_key(record.sim_signature) != row["sim_signature"]
        ):
            raise SignatureMismatchError("stored version metadata does not match its record")
        return record

    def _get_by_key(self, sim_signature: tuple[Any, ...], calculator_signature_hash: str) -> ResultRecord | None:
        key = _record_key(tuple(sim_signature), calculator_signature_hash)
        stmt = (
            self._versions.select()
            .join(self._table, self._versions.c.version_id == self._table.c.version_id)
            .where(self._table.c.record_key == key)
        )
        with self._connection() as conn:
            row = conn.execute(stmt).mappings().first()
            record = self._decode_row(row)
            if record is not None and self._database_prefix:
                operation = publication.pending_operation(conn, record.ref)
                if operation is not None:
                    # Returning None here would cause an automatic recomputation and write.
                    raise RuntimeError(f"result publication pending for operation {operation}")
            return record

    def _get_version(self, version_id: str) -> ResultRecord | None:
        with self._connection() as conn:
            row = (
                conn.execute(self._versions.select().where(self._versions.c.version_id == version_id))
                .mappings()
                .first()
            )
        return self._decode_row(row)

    def _delete(self, ref: RecordRef) -> bool:
        stmt = self._table.delete().where(self._table.c.record_key == ref.cache_key)
        if ref.version_id is not None:
            stmt = stmt.where(self._table.c.version_id == ref.version_id)
        with self._connection(writing=True) as conn, conn.begin():
            result = conn.execute(stmt)
        return result.rowcount > 0

    def _list(self, sim_signature: tuple[Any, ...] | None) -> list[RecordRef]:
        stmt = self._versions.select().select_from(self.current_versions()).add_columns(self._table.c.record_key.label("pointer_key"))
        if sim_signature is not None:
            stmt = stmt.where(self._versions.c.sim_signature == sim_identity_key(tuple(sim_signature)))
        return self._list_records(stmt, pinned=False)

    def _list_versions(self, ref: RecordRef) -> list[RecordRef]:
        stmt = self._versions.select().where(self._versions.c.record_key == ref.cache_key)
        return self._list_records(stmt, pinned=True)

    def _list_records(self, stmt: Select[Any], *, pinned: bool) -> list[RecordRef]:
        """Validate the stored JSON against its key in one ordered read."""
        # SQLite can step one row at a time. Group a few rows per network round trip
        # on drivers with server-side cursors. Refs outlive the cursor, payloads do not.
        batch_size = 8 if self.engine.dialect.supports_server_side_cursors else 1
        stmt = stmt.order_by(self._versions.c.id).execution_options(yield_per=batch_size)
        refs: list[RecordRef] = []
        with self._connection() as conn:
            self._backend._prepare_record_stream(conn)
            pending: set[str] = set()
            if not pinned and self._database_prefix:
                self._backend.begin_snapshot(conn)
                pending = publication.pending_texts(conn)
            with conn.execute(stmt) as rows:
                for row in rows.mappings():
                    if not pinned and row["pointer_key"] != row["record_key"]:
                        raise SignatureMismatchError("current cache pointer conflicts with its saved version")
                    record = self._decode_row(row)
                    if record is not None:
                        if pinned:
                            refs.append(record.ref)
                        elif not pending or pending.isdisjoint(publication.receipt_texts(record.ref)):
                            refs.append(RecordRef(record.sim_signature, record.calculator_signature_hash))
                        del record  # Release this payload before decoding the next one.
        return refs
