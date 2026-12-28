"""Read the stable identity of a saved bin query without a live registry."""

import math
from typing import Any

QUERY_TAG = "bin-query/v1"
PROJECTION_TAG = "per-bin/v1"


def recorded_name(metadata: dict[str, Any]) -> str | None:
    """Return the original registered name when a column records its query."""
    recipe = metadata.get("bin_query")
    if isinstance(recipe, (tuple, list)) and len(recipe) >= 2 and recipe[0] == QUERY_TAG and isinstance(recipe[1], str):
        return recipe[1]
    return None


def unique_label(label: str, fields: dict[str, Any]) -> str:
    name = label
    i = 1
    while name in fields:
        i += 1
        name = f"{label}#{i}"
    return name


def canonical_density(base_field: str) -> str:
    """Normalize a density query to the field's sum followed by the density suffix."""
    return f"{base_field.removesuffix('.sum')}.sum.density"


def encode_fill(value: int | float | None) -> int | str | None:
    """Distinguish integer and signed floating zeros in hashable recipe tuples."""
    return repr(value) if isinstance(value, float) else value


def decode_fill(value: Any) -> int | float | None:
    """Accept only the finite scalar encodings emitted for scalar projections."""
    if value is None or (type(value) is int and -(2**63) <= value < 2**64):
        return value
    if isinstance(value, str):
        number = float(value)
        if math.isfinite(number) and repr(number) == value:
            return number
    raise ValueError("Malformed per-bin projection fill.")


def is_projection(key: Any) -> bool:
    """Validate the static identity of an already measured calculator column."""
    if not isinstance(key, tuple) or not key or key[0] != PROJECTION_TAG:
        return False
    if len(key) != 4:
        raise ValueError("Malformed per-bin projection.")
    _, digest, unit, empty = key
    if (
        not isinstance(digest, str)
        or len(digest) != 64
        or any(c not in "0123456789abcdef" for c in digest)
        or (unit is not None and (not isinstance(unit, str) or not unit.strip()))
    ):
        raise ValueError("Malformed per-bin projection settings.")
    decode_fill(empty)
    return True
