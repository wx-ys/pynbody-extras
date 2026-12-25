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
        RESULT_STORE_SCHEMA as RESULT_STORE_SCHEMA,
        InMemoryResultStore as InMemoryResultStore,
        RecordRef as RecordRef,
        ResultRecord as ResultRecord,
        ResultStore as ResultStore,
        SignatureMismatchError as SignatureMismatchError,
        UnstableSignatureError as UnstableSignatureError,
        UnstableSimIdentityError as UnstableSimIdentityError,
        compute_calculator_key as compute_calculator_key,
    )
    from .catalog import CatalogEntry as CatalogEntry, SignatureCatalog as SignatureCatalog
    from .codec import ValueCodec as ValueCodec
    from .external import ExternalFileInspection as ExternalFileInspection, ExternalFileRef as ExternalFileRef


def __getattr__(name: str) -> Any:
    """Resolve only the defining module of the requested public name."""
    return _lazy_export(globals(), _STORE, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | _STORE.keys())


# The trusted lazy routes come from the type imports above.
__all__ = list(_STORE)
