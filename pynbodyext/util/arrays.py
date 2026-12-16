"""Helpers for safely accessing pynbody simulation arrays.

pynbody snapshots expose two kinds of arrays:

- **stored** arrays, listed by ``sim.keys()``; and
- **derived** arrays, computed on demand and accessible via ``sim[name]`` but
  *not* listed by ``sim.keys()``.

Because derived arrays are invisible to ``keys()``, a membership test such as
``name in sim.keys()`` is an unreliable existence check — it reports false
negatives and silently changes behaviour.  Probe ``sim[name]`` directly via
:func:`get_array` / :func:`has_array` instead, so every call site handles both
kinds of array the same way.

Example
-------
::

    softening = get_array(sim, "smooth")  # array or None, derived arrays included
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import ArrayLike, NDArray

    _IndexArray = NDArray[np.intp]
else:
    from typing import ForwardRef

    # get_array and has_array work without loading NumPy. Only matching
    # IDs or inspecting its signature should require the array types.
    def _array_like():
        from numpy.typing import ArrayLike

        return ArrayLike

    def _index_array():
        import numpy as np
        from numpy.typing import NDArray

        return NDArray[np.intp]

    ArrayLike = ForwardRef("_array_like()")
    _IndexArray = ForwardRef("_index_array()")

__all__ = ["get_array", "has_array", "match_ids"]


def dtype_has_metadata(dtype: np.dtype[Any]) -> bool:
    """Whether any field or subarray dtype carries user-defined metadata."""
    return (
        dtype.metadata is not None
        or (dtype.subdtype is not None and dtype_has_metadata(dtype.subdtype[0]))
        or (dtype.fields is not None and any(dtype_has_metadata(dtype.fields[name][0]) for name in dtype.names or ()))
    )


def get_array(sim: Any, name: str, default: Any = None) -> Any:
    """Return ``sim[name]`` if the array is available, otherwise *default*.

    Unlike ``name in sim.keys()``, this probes ``sim[name]`` directly, so
    pynbody *derived* arrays (which are not listed by ``keys()``) are returned
    rather than wrongly treated as missing.
    """
    try:
        return sim[name]
    except KeyError:
        return default


def has_array(sim: Any, name: str) -> bool:
    """Whether ``sim[name]`` is available (including derived arrays)."""
    try:
        sim[name]
    except KeyError:
        return False
    return True


def _id_array(values: ArrayLike, name: str) -> NDArray[Any]:
    import numpy as np

    message = f"{name} must be a one-dimensional array of integer IDs"
    if isinstance(values, (list, tuple)):
        # NumPy infers float64 for e.g. [0, 2**63 + 1] and integers for [False, 2].
        if any(isinstance(v, (bool, np.timedelta64)) or not isinstance(v, (int, np.integer)) for v in values):
            raise ValueError(message)
        return np.fromiter(map(int, values), dtype=object, count=len(values))
    array = np.asarray(values)
    if array.ndim != 1 or array.dtype.kind not in "iu" or np.ma.is_masked(values):
        raise ValueError(message)
    return array


def match_ids(reference: ArrayLike, query: ArrayLike) -> tuple[_IndexArray, _IndexArray]:
    """Locate particle or tracer IDs in query order.

    Parameters
    ----------
    reference : array-like
        Unique, one-dimensional integer IDs in the array to search.
    query : array-like
        One-dimensional integer IDs in the same namespace. Repeats are allowed.

    Returns
    -------
    i, j : ndarray of intp
        Paired row indices into reference and query. Unmatched queries are
        omitted. Both arrays are empty when there are no matches.

    Examples
    --------
    >>> i, j = match_ids([42, 7, 18], [18, 99, 42, 18])
    >>> i.tolist(), j.tolist()
    ([2, 0, 2], [0, 2, 3])
    """
    import numpy as np

    ids = _id_array(reference, "reference")
    requested = _id_array(query, "query")
    order = np.argsort(ids)
    if not order.size:
        return order, order.copy()
    ordered = ids[order]
    if np.any(ordered[1:] == ordered[:-1]):
        raise ValueError("reference IDs must be unique")

    # Narrow only in-range queries to the reference dtype. Mixed int64 and
    # uint64 would otherwise promote to float64 during the binary search.
    rows = np.flatnonzero((requested >= int(ordered[0])) & (requested <= int(ordered[-1])))
    targets = requested[rows].astype(ordered.dtype, copy=False)
    positions = np.searchsorted(ordered, targets)
    found = ordered[positions] == targets
    return order[positions[found]], rows[found]
