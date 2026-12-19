"""Result persistence seam for the calculator system.

This subpackage defines the store boundary that a database-backed adapter
(the tangos-like :mod:`~pynbodyext.sql`)
implements.  The public surface is small:

- :class:`~pynbodyext.calculate.store.codec.ValueCodec` — portable value
  serialization (numpy, pynbody arrays, scalars, nested structures).
- :class:`~pynbodyext.calculate.store.base.ResultStore` — the abstract
  persistence interface keyed on simulation + calculator identity. Saves append
  immutable versions; current-cache lookup selects the latest saved version.
- :class:`~pynbodyext.calculate.store.base.RecordRef` — a current-cache
  address or a pinned version returned by ``store()`` / ``Result.store_ref``.
- :class:`~pynbodyext.calculate.store.base.InMemoryResultStore` — the
  reference in-memory adapter.
- :class:`~pynbodyext.sql.SQLAlchemyResultStore`
  — a relational (SQLite-default) adapter; SQLAlchemy is an optional dependency
  required only when the SQL layer is used.
"""

from .base import (
    RESULT_STORE_SCHEMA,
    InMemoryResultStore,
    RecordRef,
    ResultRecord,
    ResultStore,
    SignatureMismatchError,
    UnstableSignatureError,
    UnstableSimIdentityError,
    compute_calculator_key,
)
from .catalog import CatalogEntry, SignatureCatalog
from .codec import ValueCodec
from .external import ExternalFileInspection, ExternalFileRef

__all__ = [
    "RESULT_STORE_SCHEMA",
    "ValueCodec",
    "ExternalFileRef",
    "ExternalFileInspection",
    "RecordRef",
    "ResultRecord",
    "ResultStore",
    "InMemoryResultStore",
    "compute_calculator_key",
    "UnstableSignatureError",
    "UnstableSimIdentityError",
    "SignatureMismatchError",
    "SignatureCatalog",
    "CatalogEntry",
]
