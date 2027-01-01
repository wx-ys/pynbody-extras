"""Helpers for safely accessing pynbody simulation arrays.

A snapshot's ``keys()`` lists materialized arrays, including cached derived
values. ``loadable_keys()`` describes the reader and ``derivable_keys()``
lists registered recipes. Neither guarantees that a field is available for
the current family. Probe ``sim[name]`` via :func:`get_array` or
:func:`has_array` when loading and derivation are appropriate.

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


def storage_roundoff(values: Any) -> float:
    """Relative half-spacing for data promoted from lower precision than float64.

    Model the extra rounding of a stored floating column. Consumers budget
    double-precision arithmetic and unit conversion separately.
    """
    import numpy as np

    dtype = np.asarray(values).dtype
    if dtype.kind == "f" and dtype.itemsize < np.dtype(float).itemsize:
        return float(np.finfo(dtype).eps / 2)
    return 0.0


def array_unit_source(values: Any) -> Any:
    """Find the owner of a column's units before NumPy strips metadata.

    A MaskedArray can hide its underlying SimArray. Read the mask from
    the original input. Only inspect Python sequences element by element.
    """
    import numpy as np
    from pynbody import units

    if np.ma.isMaskedArray(values) and not units.has_unit(values):
        return values.data
    if isinstance(values, (list, tuple)):
        for item in values:
            if units.has_unit(item) or units.is_unit(item) or np.ma.isMaskedArray(item):
                raise ValueError("Supply units and masks on the whole array instead of individual entries.")
            if isinstance(item, (list, tuple)):
                array_unit_source(item)
    return values


def required_array(value: Any, name: str) -> Any:
    """Read a complete column or parameter, retaining its unit owner before coercion."""
    import numpy as np

    if np.ma.is_masked(value):
        raise ValueError(f"{name} cannot contain masked values.")
    return array_unit_source(value)


def quantity_scale(value: Any, target: Any, **context: float) -> float:
    """Use the source epoch before applying any target frame factors."""
    source = value.conversion_context() if hasattr(value, "conversion_context") else {}
    if any(key in context and context[key] != factor for key, factor in source.items()):
        # A ratio of two comoving labels would cancel a/h before applying
        # their different calibrations. Convert via the source physical unit.
        physical = physical_unit(value.units)
        return value.units.ratio(physical, **(context | source)) * physical.ratio(target, **context)
    return value.units.ratio(target, **(context | source))


def quantity_values(value: Any, target: Any, **context: float) -> np.ndarray:
    """Scale a validated quantity from its own epoch into the target frame."""
    import numpy as np

    return scaled_values(np.asarray(value), quantity_scale(value, target, **context))


def scaled_values(values: np.ndarray, scale: float) -> np.ndarray:
    """Borrow unchanged values and promote before multiplication for physical units."""
    import numpy as np

    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Unit conversion must have a finite positive scale.")
    if scale == 1:
        return values
    try:
        with np.errstate(over="raise"):
            return np.multiply(values, scale, dtype=np.result_type(values.dtype, np.float64))
    except FloatingPointError as exc:
        raise ValueError("Unit conversion would overflow finite values.") from exc


def array_unit_context(values: Any, context: dict[str, float]) -> Any:
    """Return the unit source and complete a measurement's local conversion context."""
    source = array_unit_source(values)
    if hasattr(source, "conversion_context"):
        for key, number in source.conversion_context().items():
            if context.setdefault(key, number) != number:
                raise ValueError(f"Conflicting conversion context for {key!r}.")
    return source


def boundary_values(value: Any, name: str) -> Any:
    """Keep underlying units and reject missing boundaries before hashing or assignment."""
    import numpy as np

    if np.ma.isMaskedArray(value):
        from pynbody import units as pynbody_units
        from pynbody.array import SimArray

        if np.ma.is_masked(value):
            raise ValueError(f"{name} cannot contain masked boundaries.")
        return SimArray(value.data, value.units) if pynbody_units.has_unit(value) else value.data
    if isinstance(value, (list, tuple)) and any(np.ma.isMaskedArray(item) for item in value):
        items = [boundary_values(item, name) for item in value]
        return items if isinstance(value, list) else tuple(items)
    if isinstance(value, np.ndarray) and value.dtype.hasobject and any(np.ma.isMaskedArray(v) for v in value.flat):
        items_array = value.copy()
        for i, item in enumerate(value.flat):
            items_array.flat[i] = boundary_values(item, name)
        return items_array
    return value


def has_negative_weight(weights: ArrayLike, *, selected: ArrayLike | None = None) -> bool:
    """Check normalized measurements for finite negative weights on the selected rows.

    Nonfinite weights represent missing samples. Avoid allocating per-sample
    masks for the common case of a nonnegative particle column or volume.
    """
    import numpy as np

    raw = np.asarray(weights)
    if np.fmin.reduce(raw, axis=None, initial=0) >= 0:
        return False
    negative = np.isfinite(raw) & (raw < 0)
    if selected is not None:
        negative &= selected
    return bool(negative.any())


def finite_number(value: float, name: str) -> float:
    """Validate plain scalar coordinates without accepting arrays, booleans or durations."""
    import math

    import numpy as np

    message = f"{name} must be a finite number"
    if isinstance(value, (bool, np.timedelta64)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(message)
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(message) from exc
    if not math.isfinite(number):
        raise ValueError(message)
    return number


def scalar_in_units(value: Any, target: Any, name: str, **context: float) -> float:
    """Validate a finite scalar and convert an explicit unit to the target frame."""
    import numpy as np
    from pynbody import units

    if np.ma.is_masked(value):
        raise ValueError(f"{name} cannot be masked.")
    value = array_unit_context(value, context)
    if isinstance(value, str):
        value = units.Unit(value)
    if target is None and (units.has_unit(value) or units.is_unit(value)):
        raise ValueError(f"{name} has units but the column is unitless.")
    if units.has_unit(value):
        value = scaled_values(np.asarray(value), value.units.ratio(target, **context))
    elif units.is_unit(value):
        value = value.in_units(target, **context)
    raw = np.asarray(value)
    if raw.shape or raw.dtype.kind not in "iuf" or not np.isfinite(raw):
        raise ValueError(f"{name} must be a finite real scalar.")
    return float(raw)


def linear_percentiles(values: ArrayLike, levels: tuple[float, ...] | np.ndarray) -> np.ndarray:
    """Interpolate a nonempty finite sample, promoting before subtracting adjacent ranks."""
    import numpy as np

    sample = np.asarray(values, dtype=float)
    try:
        with np.errstate(over="raise", invalid="raise"):
            return np.percentile(sample, levels)
    except FloatingPointError:
        # Opposite finite extremes can have a difference outside float64.
        return np.percentile(sample * 0.5, levels) * 2


def grid_context(grid: Any) -> dict[str, float]:
    """Copy the scale factor and Hubble parameter from live or saved geometry."""
    snapshot = getattr(grid, "sim", None)
    context = snapshot.conversion_context() if snapshot is not None else getattr(grid, "conversion_context", {})
    return {k: float(v) for k, v in context.items() if k in ("a", "h")}


def split_cosmological_unit(source: Any) -> tuple[Any, Any, Any]:
    """Return the physical unit and the original rational powers of a and h."""
    from pynbody import units

    a, h = source.dimensional_project(["a", "h", "m", "kg", "s", "K", "aform", "rad"])[:2]
    return source / (units.a**a * units.h**h), a, h


def physical_unit(source: Any) -> Any:
    """Resolve cosmological factors before releasing the input snapshot."""
    return split_cosmological_unit(source)[0]


def physical_quantity(quantity: Any, context: dict[str, float]) -> Any:
    """Remove a and h from a detached array using the measured frame's conversion factors."""
    from pynbody import units

    if not context or not units.has_unit(quantity):
        return quantity
    target = physical_unit(quantity.units)
    return quantity if target == quantity.units else quantity.in_units(target, **context)


def unit_label_for_storage(unit: Any) -> str | None:
    """Retain readable unit labels and the exact numeric scale on re-parsing."""
    if unit is None or isinstance(unit, str):
        return unit
    from pynbody.units import CompositeUnit, NoUnit

    if isinstance(unit, NoUnit):
        return None
    label = str(unit)
    if isinstance(unit, CompositeUnit) and float(unit) != 1:
        # Pynbody formats a composite scale with three significant digits.
        # Replace only a lossy leading scale, keeping powers and old exact
        # labels (and therefore their existing value hashes) unchanged.
        displayed, separator, bases = label.partition(" ")
        if float(displayed) != float(unit):
            return f"{float(unit)!r}{separator}{bases}"
    return label


def dtype_has_metadata(dtype: np.dtype[Any]) -> bool:
    """Whether any field or subarray dtype carries user-defined metadata."""
    return (
        dtype.metadata is not None
        or (dtype.subdtype is not None and dtype_has_metadata(dtype.subdtype[0]))
        or (dtype.fields is not None and any(dtype_has_metadata(dtype.fields[name][0]) for name in dtype.names or ()))
    )


def get_array(sim: Any, name: str, default: Any = None) -> Any:
    """Return ``sim[name]`` if the array is available, otherwise *default*.

    This also probes cold disk fields and derivations that have yet to
    appear in ``sim.keys()``.

    Parameters
    ----------
    sim : mapping or SimSnap
        Source supporting particle field lookup.
    name : str
        Requested field.
    default : object, optional
        Value to return when the lookup raises KeyError.

    Returns
    -------
    object
        Original field or the supplied default.

    See Also
    --------
    has_array : Probe the same lookup when only availability matters.

    Notes
    -----
    Field access can trigger lazy loading or derivation. Exceptions other
    than KeyError propagate. A returned array can share snapshot storage.

    Examples
    --------
    >>> from pynbodyext.util.arrays import get_array
    >>> get_array({}, "mass", default="missing")
    'missing'
    """
    try:
        return sim[name]
    except KeyError:
        return default


def has_array(sim: Any, name: str) -> bool:
    """Test whether a field lookup succeeds, including derived arrays.

    Parameters
    ----------
    sim : mapping or SimSnap
        Input that can load or derive the named field.
    name : str
        Field to request.

    Returns
    -------
    bool
        False on KeyError. Other exceptions propagate.

    See Also
    --------
    get_array : Return the field or a fallback in one lookup.

    Notes
    -----
    The lookup can trigger IO or derivation. Presence alone does not
    establish that values are finite or use the required units.

    Examples
    --------
    >>> from pynbodyext.util.arrays import has_array
    >>> has_array({"mass": [2]}, "mass")
    True
    """
    try:
        sim[name]
    except KeyError:
        return False
    return True


def integer_ids(values: ArrayLike, name: str, *, unique: bool = False) -> NDArray[Any]:
    """Validate an ID column without coercing mixed signed and unsigned integers.

    Repetitions are legal for queries. Require uniqueness for physical cohorts
    or when using IDs as keys. Array inputs can share memory with the source.
    """
    import numpy as np

    message = f"{name} must be a one-dimensional array of integer IDs"
    if isinstance(values, (list, tuple)):
        # NumPy infers float64 for e.g. [0, 2**63 + 1] and integers for [False, 2].
        if any(isinstance(v, (bool, np.timedelta64)) or not isinstance(v, (int, np.integer)) for v in values):
            raise ValueError(message)
        array = np.fromiter(map(int, values), dtype=object, count=len(values))
    else:
        array = np.asarray(values)
        if array.ndim != 1 or array.dtype.kind not in "iu" or np.ma.is_masked(values):
            raise ValueError(message)
    if unique and len(set(array)) != len(array):
        raise ValueError(f"{name} must contain unique IDs.")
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

    Notes
    -----
    Sort unique reference IDs and search for exact integer matches, restricting queries
    to the reference range before conversion. The paired indices satisfy reference[i] ==
    query[j] for arrays. Repeated queries repeat the matched reference row. Use j to
    align measurements back to the original query positions.

    Examples
    --------
    >>> from pynbodyext.util.arrays import match_ids
    >>> i, j = match_ids([42, 7, 18], [18, 99, 42, 18])
    >>> i.tolist(), j.tolist()
    ([2, 0, 2], [0, 2, 3])
    """
    import numpy as np

    ids = integer_ids(reference, "reference")
    requested = integer_ids(query, "query")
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


def wrap_axis(values: np.ndarray, edges: np.ndarray) -> None:
    """Wrap only exterior coordinates in place, preserving interior face ownership."""
    import numpy as np

    lo, hi = edges[0], edges[-1]
    outside = (values < lo) | (values >= hi)
    if np.any(outside):
        wrapped = (values[outside] - lo) % (hi - lo) + lo
        values[outside] = np.where(wrapped == hi, np.nextafter(hi, lo), wrapped)


def lengths_in_kpc(values: Any) -> np.ndarray:
    """Check finite physical lengths and return plain kpc values."""
    import numpy as np
    from pynbody import units

    if np.ma.is_masked(values):
        raise ValueError("Positions and grid edges cannot be masked.")
    if isinstance(values, (list, tuple)) and any(
        isinstance(v, str) or units.has_unit(v) or units.is_unit(v) or np.ma.isMaskedArray(v) for v in values
    ):
        values = [scalar_in_units(v, "kpc", "coordinate") for v in values]
    else:
        values = array_unit_source(values)
    if units.has_unit(values):
        context = values.conversion_context() if hasattr(values, "conversion_context") else {}
        scale = float(values.units.ratio("kpc", **context))
        raw = np.asarray(values)
        # Dividing by the exact count of subunits rounds only once. For
        # example 700 / 1000 agrees with 0.7, while 700 * 0.001 does not.
        if 2**-53 <= scale < 1 and (1 / scale).is_integer() and raw.dtype.kind in "iuf":
            values = np.divide(raw, 1 / scale, dtype=np.result_type(raw.dtype, np.float64))
        else:
            values = scaled_values(raw, scale)
    if np.asarray(values).dtype.kind not in "iuf" or not np.isfinite(values).all():
        raise ValueError("Positions and grid edges must be finite real lengths.")
    return np.asarray(values, dtype=float)


def increasing_edges(values: Any, name: str) -> np.ndarray:
    """Validate a strictly increasing finite axis."""
    import numpy as np

    edges = np.atleast_1d(np.asarray(values, dtype=float))
    if edges.ndim != 1 or not np.isfinite(edges).all() or np.any(np.diff(edges) <= 0):
        raise ValueError(f"{name} must be a finite, strictly increasing one-dimensional sequence.")
    return edges


def box_length(box_size: Any) -> float:
    """Require a finite positive scalar in the caller's coordinate units."""
    import numpy as np

    raw = np.asarray(box_size)
    if np.ma.is_masked(box_size) or raw.shape or raw.dtype.kind not in "iuf" or not 0 < raw < np.inf:
        raise ValueError("box_size must be a finite positive length.")
    return float(raw)
