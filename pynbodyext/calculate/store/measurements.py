"""Locally known portable measurement products. No imports from upper layers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from pynbodyext import _assembly

_RECORDS: dict[str, type[Measurement]] = {}


class Measurement(dict[str, Any]):
    """A mapping with named measurement fields and attribute access.

    Notes
    -----
    Use item access for names that collide with mapping methods. Attribute
    lookup of an absent field raises AttributeError. Inspect the record type
    before restoring a typed result.

    Examples
    --------
    >>> from pynbodyext.calculate.store.measurements import Measurement
    >>> data = Measurement(count=3)
    >>> assert data["count"] == data.count == 3
    """

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        _RECORDS[cls.record_type()] = cls

    @classmethod
    def record_type(cls) -> str:
        """Return the fully qualified class name used to identify this measurement type."""
        return f"{cls.__module__}.{cls.__qualname__}"

    if not TYPE_CHECKING:

        def __getattr__(self, name: str) -> Any:
            try:
                return self[name]
            except KeyError:
                raise AttributeError(name) from None

    @staticmethod
    def restore(name: str, values: dict[str, Any]) -> Measurement:
        # Never import or run a constructor named by a stored payload.
        """Rebuild the registered measurement subclass or fall back to a plain Measurement for an unknown name."""
        _assembly.prepare_record(name)
        cls = _RECORDS.get(name, Measurement)
        record = dict.__new__(cls)
        dict.update(record, values)
        return record
