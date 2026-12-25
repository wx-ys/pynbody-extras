"""Validate an upstream calculator against its registered public identity."""

from typing import Any, TypeGuard

from pynbodyext.calculate.interfaces import registered_signature_type


def is_measurement(value: object, name: str) -> TypeGuard[Any]:
    """Check the original class, including subclasses, without loading other providers."""
    cls = registered_signature_type(f"pynbodyext.properties.{name}")
    return cls is not None and isinstance(value, cls)
