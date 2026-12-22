"""Scalar integer checks shared by measurements and catalogue analysis."""

from typing import Any, TypeGuard

import numpy as np


def is_integer(value: object, minimum: int | None = None) -> TypeGuard[int | np.integer[Any]]:
    """Accept integer scalars, optionally with an inclusive lower bound."""
    # bool subclasses int, and timedelta64 (including NaT) subclasses np.integer.
    if not isinstance(value, (int, np.integer)) or isinstance(value, (bool, np.timedelta64)):
        return False
    return minimum is None or int(value) >= int(minimum)


def check_integer(value: object, name: str, minimum: int = 1) -> None:
    """Validate a recipe parameter without changing its stored scalar type."""
    if not is_integer(value, minimum):
        raise ValueError(f"{name} must be an integer of at least {minimum}.")


def as_integer(value: object, name: str, minimum: int = 1) -> int:
    """Return a Python integer for indexing, counts and random seeds."""
    if not is_integer(value, minimum):
        raise ValueError(f"{name} must be an integer >= {minimum}.")
    return int(value)
