"""Resolve policies for Database-owned engines and standalone SQL adapters."""

from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

from sqlalchemy import URL, Engine, create_engine, make_url

from .base import SQLBackend
from .postgresql import PostgreSQLBackend
from .sqlite import SQLiteBackend

if TYPE_CHECKING:
    import os

    from sqlalchemy import Connection, Insert
    from sqlalchemy.orm import Session

_DEFAULTS: dict[str, SQLBackend] = {b.dialect: b for b in (SQLiteBackend(), PostgreSQLBackend())}


def _default(name: str) -> SQLBackend:
    try:
        return _DEFAULTS[name]
    except KeyError:
        raise ValueError(f"unsupported SQL backend {name!r}, supply a matching SQLBackend") from None


def backend_for(bind: Connection | Engine) -> SQLBackend:
    """Resolve the dialect policy for a SQLAlchemy engine or connection.

    Parameters
    ----------
    bind : Connection or Engine
        Active SQLAlchemy bind. For session work pass session.connection().

    Returns
    -------
    SQLBackend
        Matching explicit override or the built-in dialect policy.

    See Also
    --------
    open_database : Bind a backend when creating an engine.

    Notes
    -----
    The pynbodyext_backend execution option takes priority. An unsupported dialect without a
    policy or a mismatched override raises ValueError. Resolution leaves transaction control
    with the caller.

    Examples
    --------
    >>> from sqlalchemy import create_engine
    >>> from pynbodyext.sql import backend_for
    >>> engine = create_engine("sqlite://")
    >>> with engine.connect() as conn:
    ...     policy = backend_for(conn)
    >>> assert policy.dialect == "sqlite"
    >>> engine.dispose()
    """
    policy = bind.get_execution_options().get("pynbodyext_backend")
    if policy is None:
        return _default(bind.dialect.name)
    if not isinstance(policy, SQLBackend) or policy.dialect != bind.dialect.name:
        raise ValueError("SQL backend must match the engine dialect")
    return policy


def _sql_url(target: str | URL) -> URL:
    url = make_url(target)
    if url.drivername == "postgresql":
        return url.set(drivername="postgresql+psycopg")
    return url


def standalone_engine(target: str | URL | Engine) -> Engine:
    """Use the same default driver without changing caller-owned engine policies."""
    return target if isinstance(target, Engine) else create_engine(_sql_url(target))


def open_database(
    target: str | os.PathLike[str] | URL,
    *,
    read_only: bool,
    journal_mode: str | None,
    wal_autocheckpoint: int | None,
    backend: SQLBackend | None,
) -> tuple[Engine, Path | None]:
    """Create a SQLAlchemy engine and attach the selected database backend.

    Parameters
    ----------
    target : str, path-like or URL
        SQLite file path or SQLAlchemy URL. Use sqlite:// for an in-memory engine.
    read_only : bool
        Require read-only connections. SQLite needs an existing file for this mode.
    journal_mode : str or None
        SQLite journal policy, wal or delete, or None to retain the existing mode.
    wal_autocheckpoint : int or None
        SQLite page threshold per connection. Zero disables automatic checkpointing.
    backend : SQLBackend or None
        Matching dialect policy override or None for the built-in policy.

    Returns
    -------
    tuple of Engine and Path or None
        Engine with an absolute path for file-backed SQLite, otherwise no local path.
        Dispose the engine after use.

    See Also
    --------
    backend_for : Retrieve the attached policy.
    pynbodyext.Database : Prepare the journal and initialize application tables.

    Notes
    -----
    A plain path is resolved locally. A bare PostgreSQL URL selects the psycopg driver.
    SQLite journal settings require writable access. Opening the engine alone performs no
    schema initialization and a connection may be established lazily.

    Examples
    --------
    >>> from pynbodyext.sql import open_database, backend_for
    >>> engine, path = open_database("sqlite://", read_only=False, journal_mode=None,
    ...                              wal_autocheckpoint=None, backend=None)
    >>> assert path is None and backend_for(engine).dialect == "sqlite"
    >>> engine.dispose()
    """
    # A single letter followed by :// can be a Windows drive with a repeated slash.
    if isinstance(target, URL) or isinstance(target, str) and re.match(r"^[\w+.-]{2,}://", target):
        url = _sql_url(target)
    else:
        url = URL.create("sqlite", database=str(Path(target).absolute()))
    name = url.get_backend_name()
    policy = backend if backend is not None else _default(name)
    if not isinstance(policy, SQLBackend) or policy.dialect != name:
        raise ValueError("SQL backend must match the URL dialect")
    engine, path = policy.open_engine(
        url, read_only=read_only, journal_mode=journal_mode, wal_autocheckpoint=wal_autocheckpoint
    )
    engine.update_execution_options(pynbodyext_backend=policy)
    return engine, path


def insert_once(session: Session, target: Any) -> Insert:
    """Build a dialect-specific insert that ignores uniqueness conflicts.

    Parameters
    ----------
    session : Session
        SQLAlchemy session whose connection determines the backend.
    target : Table or mapped class
        Destination understood by the dialect's insert builder.

    Returns
    -------
    Insert
        Unexecuted statement supporting values and returning.

    See Also
    --------
    backend_for : Select the policy using the session connection.

    Notes
    -----
    Execution and commit remain with the caller. On a uniqueness conflict the existing row
    survives unchanged. Validate its contents separately if the application requires
    equivalence.

    Examples
    --------
    >>> from sqlalchemy import Column, Integer, MetaData, Table, create_engine, select
    >>> from sqlalchemy.orm import Session
    >>> from pynbodyext.sql import insert_once
    >>> engine = create_engine("sqlite://")
    >>> table = Table("ids", MetaData(), Column("id", Integer, primary_key=True))
    >>> table.metadata.create_all(engine)
    >>> with Session(engine) as session, session.begin():
    ...     statement = insert_once(session, table).values(id=7)
    ...     _ = session.execute(statement)
    ...     _ = session.execute(statement)
    ...     found = session.scalars(select(table.c.id)).all()
    >>> assert found == [7]
    >>> engine.dispose()
    """
    return backend_for(session.connection()).insert_once(target)
