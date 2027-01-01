"""Read managed publication state without loading Database models or creating tables."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any

from sqlalchemy import Boolean, Integer, String, Text, column, inspect, select, table

if TYPE_CHECKING:
    from sqlalchemy import ColumnElement, Connection

    from pynbodyext.calculate.store.base import RecordRef


# A read-only projection of the existing Database journal. Keep it out of both
# standalone adapters' MetaData so opening a store never installs this schema.
save_operations = table(
    "pynbodyext_database_saves",
    column("id", String(36)),
    column("input_id", Integer),
    column("run_id", String(36)),
    column("signature_text", Text),
    column("ref_json", Text),
    column("reused", Boolean),
    column("completed", Boolean),
)


def has_save_operations(conn: Connection) -> bool:
    """Read the active schema on this connection. A Database can attach after a store opens."""
    return inspect(conn).has_table(save_operations.name)


def pending_receipt(columns: Any) -> ColumnElement[bool]:
    """An incomplete reuse leaves the original confirmed version available."""
    return columns.completed.is_(False) & columns.reused.is_(False) & columns.ref_json.is_not(None)


def receipt_texts(ref: RecordRef) -> tuple[str, ...]:
    """Match historical JSON spellings of one typed Database receipt.

    Only a halo number can be a float. JSON preserves the sign of zero
    while RecordRef equality deliberately treats both signs as one ID.
    """
    text = ref.to_json()
    signature = ref.sim_signature
    if len(signature) >= 3 and signature[-3] == "halo" and type(signature[-2]) is float and signature[-2] == 0.0:
        opposite = replace(ref, sim_signature=(*signature[:-2], -signature[-2], signature[-1]))
        return text, opposite.to_json()
    return (text,)


def pending_operation(conn: Connection, ref: RecordRef) -> str | None:
    """Return an unconfirmed producer's operation id for a pinned receipt."""
    if ref.version_id is None:
        raise ValueError("publication checks require a pinned receipt")
    if has_save_operations(conn):
        columns = save_operations.c
        stmt = select(columns.id).where(pending_receipt(columns))
        # Use one bind even when a signed zero has two JSON spellings.
        for text in receipt_texts(ref):
            operation_id = conn.scalar(stmt.where(columns.ref_json == text))
            if operation_id is not None:
                return operation_id
    return None


def pending_texts(conn: Connection) -> set[str]:
    """Read pending receipts once for the current pointer scan in the same snapshot."""
    if not has_save_operations(conn):
        return set()
    columns = save_operations.c
    return set(conn.scalars(select(columns.ref_json).where(pending_receipt(columns))))
