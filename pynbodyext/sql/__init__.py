"""Optional SQL adapters shared by Database, ORM and standalone result stores."""

from .backends import backend_for, insert_once, open_database
from .base import SQLBackend
from .postgresql import PostgreSQLBackend
from .sqlite import CheckpointResult, SQLiteBackend, SQLiteFile
from .store import SQLAlchemyResultStore

__all__ = [
    "CheckpointResult",
    "PostgreSQLBackend",
    "SQLAlchemyResultStore",
    "SQLBackend",
    "SQLiteBackend",
    "SQLiteFile",
    "backend_for",
    "insert_once",
    "open_database",
]
