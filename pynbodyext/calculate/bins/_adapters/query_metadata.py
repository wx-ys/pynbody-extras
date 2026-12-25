"""Read the stable identity of a saved bin query without a live registry."""

from typing import Any

QUERY_TAG = "bin-query/v1"


def recorded_name(metadata: dict[str, Any]) -> str | None:
    """Return the original registered name when a column records its query."""
    recipe = metadata.get("bin_query")
    if isinstance(recipe, (tuple, list)) and len(recipe) >= 2 and recipe[0] == QUERY_TAG and isinstance(recipe[1], str):
        return recipe[1]
    return None
