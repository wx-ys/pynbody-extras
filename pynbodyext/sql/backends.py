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
    """Read the engine-local override, including from an ORM session's connection."""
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
    """Resolve paths without reparsing file names as URLs or exposing URL passwords."""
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
    """Construct idempotent inserts using the active bind and caller's transaction."""
    return backend_for(session.connection()).insert_once(target)
