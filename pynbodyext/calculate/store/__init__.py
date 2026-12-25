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

from typing import TYPE_CHECKING, Any

from pynbodyext._routes import STORE as _STORE
from pynbodyext.util._module_aliases import lazy_export as _lazy_export

if TYPE_CHECKING:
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


def __getattr__(name: str) -> Any:
    """Resolve only the defining module of the requested public name."""
    return _lazy_export(globals(), _STORE, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | _STORE.keys())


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
