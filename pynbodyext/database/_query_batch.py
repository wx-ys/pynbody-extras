"""Bound SQLite metadata statements on the caller's existing connection."""

from __future__ import annotations

import sqlite3
from itertools import islice
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from collections.abc import Collection, Iterator

    from sqlalchemy import Connection, Row, Select, SQLColumnExpression
    from sqlalchemy.orm import Session


def key_batches(
    connection: Connection, keys: Collection[Any], *, width: int = 1, reserved: int = 0
) -> Iterator[list[Any]]:
    """Leave room for fixed parameters and every component of a composite key."""
    if not keys:
        return
    driver = cast("sqlite3.Connection", connection.connection.driver_connection)
    room = driver.getlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER) - reserved
    batch_size = min(500, room // width)
    if batch_size < 1:
        raise ValueError("SQLite's variable limit is too small for this metadata query")
    keys_iter = iter(keys)
    while batch := list(islice(keys_iter, batch_size)):
        yield batch


def matching_rows(
    session: Session, stmt: Select[Any], column: SQLColumnExpression[Any], keys: Collection[Any], *, width: int = 1
) -> Iterator[Row[Any]]:
    """Select unique scalar or composite keys within this connection's bind limit."""
    if not keys:
        return
    reserved = len(stmt.compile().params or {})
    for batch in key_batches(session.connection(), keys, width=width, reserved=reserved):
        yield from session.execute(stmt.where(column.in_(batch)))
