"""Bin axis definitions, edge-generation algorithms, and axis registries.

This module provides the :class:`BinAxis` value object (per-axis bin edges,
centers, widths, and physical measure), the :class:`BinAxisAccessor` used by
``bins.axes[...]``, the built-in edge algorithms (:func:`register_bin_algorithm`,
``BIN_ALGORITHMS``), and the extensible axis-property / measure registries.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, overload

import numpy as np
from pynbody.array import SimArray

from pynbodyext.calculate.display import compact_repr
from pynbodyext.kernels.intervals import assign_intervals
from pynbodyext.util._integers import is_integer
from pynbodyext.util._type import register_annotation_names
from pynbodyext.util.arrays import unit_label_for_storage

from ._axis_edges import (
    BIN_ALGORITHMS as BIN_ALGORITHMS,
    _as_1d_array,
    register_bin_algorithm as register_bin_algorithm,
)

# The edge algorithms live in their own module; re-exported because
# ``bins.axes`` is the import path the bin nodes and ``bins`` use.
from ._query_forms import query_form
from .registries import (
    AXIS_MEASURE_TYPES,
    AXIS_MEASURES,
    AXIS_PROPERTIES,
    BinDerivedCondition as BinDerivedCondition,
    BinDerivedFunc as BinDerivedFunc,
    BinDerivedSpec as BinDerivedSpec,
    register_axis_measure as _register_axis_measure,
    register_axis_property as _register_axis_property,
    register_measure_type as _register_measure_type,
)

AxisPropertyFunc = Callable[["BinAxis"], Any]


def axis_matches(axis: BinAxis, names: set[str]) -> bool:
    """Whether *axis* matches any of *names* (by alias or field prop)."""
    return axis.alias in names or (isinstance(axis.prop, str) and axis.prop in names)


class BinAxisAccessor:
    """Look up grid axes by alias or position in bin order.

    Parameters
    ----------
    axes : tuple of BinAxis
        Ordered interval geometries.
    owner : BinNDResult, optional
        Live result needed for a local measure override.

    Returns
    -------
    BinAxisAccessor
        The iterable grid.axes interface. Indexing it returns one BinAxis.

    See Also
    --------
    BinAxis : Inspect the interval geometry and assign coordinates.

    Notes
    -----
    String subscripts and attributes use the alias. Integer indexing follows
    storage order. The find method also accepts field names. Changing the measure
    type through set_measure_type invalidates the owning result’s dependent
    density cache.

    Examples
    --------
    Use a stellar snapshot sim at x = [0.25, 0.75, 1.5] kpc with y = z = 0.5 kpc
    and masses [1, 3, 5] Msol.

    >>> import numpy as np
    >>> from pynbodyext.calculate.bins import BinAxisAccessor, Bin1D
    >>> x = Bin1D("x", edges=[0, 1, 2])
    >>> grid = x(sim)
    >>> assert isinstance(grid.axes, BinAxisAccessor)
    >>> assert grid.axes.x is grid.axes["x"] is grid.axes[0]
    >>> np.testing.assert_allclose(grid.axes.x.centers, [0.5, 1.5])
    """

    def __init__(self, axes: tuple[BinAxis, ...], owner: Any = None) -> None:
        self._axes = axes
        self._owner = owner  # BinNDResult that owns this accessor

    @property
    def extent(self) -> list[float]:
        """``[min0, max0, min1, max1, ...]`` covering every axis."""
        ex: list[float] = []
        for axis in self._axes:
            ex.extend([float(axis.mins[0]), float(axis.maxs[-1])])
        return ex

    def __getitem__(self, key: int | str) -> BinAxis:
        """Look up a bin axis by integer position or alias."""
        if is_integer(key):
            return self._axes[int(key)]
        if not isinstance(key, str):
            raise TypeError("Choose an axis by integer index or alias.")
        for ax in self._axes:
            if ax.alias == key:
                return ax
        raise KeyError(f"No bin axis {key!r}.")

    def __getattr__(self, name: str) -> BinAxis:
        # Avoid recursing on internal dunder/private names
        if name.startswith("_"):
            raise AttributeError(name)
        for ax in self._axes:
            if ax.alias == name:
                return ax
        raise AttributeError(f"No bin axis {name!r}.")

    def find(self, aliases: set[str]) -> BinAxis:
        """Return the axis matching any of *aliases* (alias or prop name)."""
        for axis in self._axes:
            if axis_matches(axis, aliases):
                return axis
        raise KeyError(f"No axis matching {sorted(aliases)!r}.")

    @query_form("axes", "measure_types")
    def set_measure_type(self, alias: str, type_name: str | None) -> None:
        """Assign each bin a linear width, projected annular area or spherical shell volume.

        Subsets inherit the nearest override for each axis. Changing a subset
        leaves siblings and its parent unchanged. Cached densities on this
        grid and its descendants are invalidated.

        Parameters
        ----------
        alias : str
            The axis alias (or prop name) to assign the measure type to.
        type_name : str or None
            A measure type name previously registered via
            :meth:`BinAxis.register_measure_type`.  Built-in types include
            ``"spherical_shell"``, ``"annulus"``, and ``"linear"``.  Pass
            ``None`` to clear a previously set per-instance override.

        Notes
        -----
        For bounds a and b the linear width is b-a, annulus area is pi (b²-a²), and shell volume is 4 pi
        (b³-a³)/3. Overriding a live grid's measure type changes density normalization without moving
        the particles. Pass None to restore the default.

        Examples
        --------
        >>> import numpy as np
        >>> import pynbody
        >>> from pynbody.array import SimArray
        >>> from pynbodyext.calculate import Bin1D
        >>> sim = pynbody.new(star=2)
        >>> sim["pos"] = SimArray([[0.2, 0, 0], [0.4, 0, 0]], "kpc")
        >>> sim["mass"] = SimArray([1.0, 3.0], "Msol")
        >>> grid = Bin1D("rxy", edges=[0, 2])(sim)
        >>> np.testing.assert_allclose(grid["measure"], [4 * np.pi])
        >>> grid.axes.set_measure_type("rxy", "linear")
        >>> np.testing.assert_allclose(grid["measure"], [2])
        """
        if self._owner is None:
            raise RuntimeError("BinAxisAccessor.set_measure_type requires an owning BinNDResult.")
        try:
            axis = self[alias]
        except KeyError:
            axis = self.find({alias})
        self._owner._set_axis_measure_type(axis.alias, type_name)

    def __iter__(self):
        """Iterate over the axes in grid order."""
        return iter(self._axes)

    def __len__(self) -> int:
        return len(self._axes)

    def __repr__(self) -> str:
        aliases = ", ".join(ax.alias for ax in self._axes)
        return f"<BinAxisAccessor [{aliases}]>"

    def __dir__(self) -> list[str]:
        return [ax.alias for ax in self._axes] + list(super().__dir__())

    def _ipython_key_completions_(self) -> list[str]:
        return [ax.alias for ax in self._axes]


def has_axis(names: set[str]) -> BinDerivedCondition:
    """Create a grid predicate matching at least one axis name.

    Parameters
    ----------
    names : set of str
        Candidate aliases or string-valued coordinate names.

    Returns
    -------
    callable
        A predicate accepting a grid and returning a Boolean.

    See Also
    --------
    has_axes : Require a match from each of several groups.

    Notes
    -----
    A match can come from the alias or the coordinate itself. Use the physical
    axis constraints of derived for estimators requiring a particular geometry.

    Examples
    --------
    Use a stellar snapshot sim at x = [0.25, 0.75, 1.5] kpc with y = z = 0.5 kpc
    and masses [1, 3, 5] Msol.

    >>> from pynbodyext.calculate.bins import has_axis, Bin1D
    >>> x = Bin1D("x", edges=[0, 1, 2])
    >>> grid = x(sim)
    >>> accept = has_axis({"x", "rxy"})
    >>> assert accept(grid)
    >>> assert not has_axis({"y"})(grid)
    """
    return lambda bins: any(axis_matches(axis, names) for axis in bins.axes)


def has_axes(*groups: set[str]) -> BinDerivedCondition:
    """Create a grid predicate requiring a match for every axis-name group.

    Parameters
    ----------
    *groups : set of str
        Each group supplies alternative aliases or string coordinate names.

    Returns
    -------
    callable
        A Boolean predicate on a grid.

    See Also
    --------
    has_axis : Test any one name from a single group.

    Notes
    -----
    Combine the has_axis checks by logical AND. Matching is independent of axis
    order and overlapping groups can match the same axis. Check the dimensions and
    physical coordinate order separately when they matter.

    Examples
    --------
    Use a stellar snapshot sim at x = [0.25, 0.75, 1.5] kpc with y = z = 0.5 kpc
    and masses [1, 3, 5] Msol.

    >>> from pynbodyext.calculate.bins import has_axes, Bin1D
    >>> x = Bin1D("x", edges=[0, 1, 2])
    >>> y = Bin1D("y", edges=[0, 1])
    >>> accept = has_axes({"x"}, {"y"})
    >>> assert accept((x @ y)(sim))
    >>> assert not accept(x(sim))
    """
    return lambda bins: all(has_axis(group)(bins) for group in groups)


@dataclass(frozen=True)
class BinAxis:
    """Materialize one coordinate axis with explicit lower and upper boundaries.

    Parameters
    ----------
    alias : str
        Short lookup name in the owning grid.
    prop : str, callable or calculator
        Particle coordinate used to determine membership.
    mins, maxs : array-like
        Lower and upper coordinates respectively, one pair per bin in axis units.
    include_rightmost : bool, default True
        Include the final upper edge.
    units : unit-like, optional
        Physical unit of the coordinate values.

    Returns
    -------
    BinAxis
        An axis with nbins, centers, widths, edges and coordinate-dependent
        measure. The assign method returns indices and a validity mask.

    See Also
    --------
    Bin1D : Generate an axis from a particle field and range.

    Notes
    -----
    Each bin has midpoint (min + max)/2 and width max - min. Use ascending,
    non-overlapping intervals. Assignment includes lower edges, drops gaps and
    excludes upper edges except for the optional final boundary. Invalid
    coordinates receive index -1.

    Examples
    --------
    Test a gap, the final boundary and a nonfinite coordinate.

    >>> import numpy as np
    >>> from pynbodyext.calculate.bins import BinAxis
    >>> axis = BinAxis("r", "r", np.array([0.0, 2.0]), np.array([1.0, 4.0]))
    >>> idx, valid = axis.assign(np.array([0.5, 1.0, 4.0, np.nan]))
    >>> np.testing.assert_array_equal(idx, [0, -1, 1, -1])
    >>> np.testing.assert_array_equal(valid, idx >= 0)
    >>> np.testing.assert_allclose(axis.centers, [0.5, 3])
    """

    alias: str
    prop: Any
    mins: np.ndarray
    maxs: np.ndarray
    include_rightmost: bool = True
    units: Any | None = None

    @overload
    @classmethod
    def register_property(
        cls, name: AxisPropertyFunc, func: None = None, *, overwrite: bool = False
    ) -> AxisPropertyFunc: ...
    @overload
    @classmethod
    def register_property(cls, name: str, func: AxisPropertyFunc, *, overwrite: bool = False) -> AxisPropertyFunc: ...
    @overload
    @classmethod
    def register_property(
        cls, name: str, func: None = None, *, overwrite: bool = False
    ) -> Callable[[AxisPropertyFunc], AxisPropertyFunc]: ...
    @classmethod
    def register_property(
        cls, name: str | AxisPropertyFunc, func: AxisPropertyFunc | None = None, *, overwrite: bool = False
    ) -> AxisPropertyFunc | Callable[[AxisPropertyFunc], AxisPropertyFunc]:
        """Register a computed attribute on every bin axis in this process.

        Parameters
        ----------
        name : str or callable
            Attribute name, or the function itself when used as a bare decorator.
        func : callable, optional
            Function accepting one BinAxis. Omit for decorator syntax.
        overwrite : bool, default False
            Permit replacing a registered property. Duplicates otherwise raise KeyError.

        Returns
        -------
        callable
            The registered function, or a decorator when only a name was given.

        See Also
        --------
        BinAxis.register_axis_measure : Set the physical measure used for densities.

        Notes
        -----
        An unknown attribute is looked up in the property registry. Existing class
        attributes take precedence. The bare decorator infers the function name.
        Use @BinAxis.register_property("custom_name") for an explicit name or
        BinAxis.register_property("custom_name", func) for direct registration.

        Examples
        --------
        Register the example once in a fresh process.

        >>> import numpy as np
        >>> from pynbodyext.calculate.bins import BinAxis
        >>> @BinAxis.register_property
        ... def example_half_width(axis):
        ...     return axis.widths / 2
        >>> axis = BinAxis("x", "x", np.array([0, 1]), np.array([1, 3]))
        >>> np.testing.assert_allclose(axis.example_half_width, [0.5, 1])
        """
        if callable(name):
            actual_func = name
            _register_axis_property(actual_func.__name__, actual_func, overwrite=overwrite)
            return actual_func

        def decorator(property_func: AxisPropertyFunc) -> AxisPropertyFunc:
            _register_axis_property(name, property_func, overwrite=overwrite)
            return property_func

        if func is None:
            return decorator
        return decorator(func)

    def __post_init__(self) -> None:
        object.__setattr__(self, "mins", np.asanyarray(self.mins))
        object.__setattr__(self, "maxs", np.asanyarray(self.maxs))
        mins = _as_1d_array(self.mins, name="mins")
        maxs = _as_1d_array(self.maxs, name="maxs")
        if mins.shape != maxs.shape:
            raise ValueError("mins and maxs must have the same shape.")
        if mins.size == 0:
            raise ValueError("an axis must contain at least one bin.")
        if not np.all(mins < maxs):
            raise ValueError("each bin must satisfy min < max.")
        if not np.all(mins[1:] >= mins[:-1]) or not np.all(maxs[1:] >= maxs[:-1]):
            raise ValueError("bin bounds must be monotonic.")
        if mins.size > 1 and not np.all(maxs[:-1] <= mins[1:]):
            raise ValueError("bins must not overlap.")

    @property
    def nbins(self) -> int:
        """Number of bins along this axis."""
        return int(len(self.mins))

    def __repr__(self) -> str:
        prop = ""
        if isinstance(self.prop, str) and self.prop != self.alias:
            prop = f", prop={compact_repr(self.prop, max_length=36)}"
        units = unit_label_for_storage(getattr(self.mins, "units", None)) or unit_label_for_storage(self.units)
        # Endpoints do not imply continuous coverage. Preserve integer precision.
        return (
            f"{type(self).__name__}(alias={compact_repr(self.alias, max_length=36)}{prop}, nbins={self.nbins}, "
            f"first_low={np.asarray(self.mins)[0]}, last_high={np.asarray(self.maxs)[-1]}, "
            f"units={units!r}, include_rightmost={self.include_rightmost})"
        )

    def _bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """Promote before arithmetic, preserving SimArray units and native membership edges."""
        dtype = np.result_type(np.float64, self.mins.dtype, self.maxs.dtype)
        return self.mins.astype(dtype, copy=False), self.maxs.astype(dtype, copy=False)

    @property
    @query_form("axes", "properties", "axis_properties")
    def centers(self) -> np.ndarray:
        """Return the arithmetic centre between each bin's lower and upper bounds.

        Notes
        -----
        Lower and upper bounds a, b yield the arithmetic centre (a+b)/2 and width b-a in coordinate
        units even for logarithmic spacing. Gaps between bins do not add width.

        Examples
        --------
        >>> import numpy as np
        >>> from pynbodyext.calculate import BinAxis
        >>> a = BinAxis("x", "x", np.array([0.0, 3.0]), np.array([1.0, 5.0]))
        >>> np.testing.assert_allclose(a.centers, [0.5, 4])
        >>> np.testing.assert_allclose(a.widths, [1, 2])
        """
        low, high = self._bounds()
        return 0.5 * low + 0.5 * high

    @property
    def widths(self) -> np.ndarray:
        """Bin widths (``maxs - mins``)."""
        low, high = self._bounds()
        return high - low

    @property
    def is_continuous(self) -> bool:
        """Whether adjacent bins share edges (no gaps)."""
        return bool(self.nbins == 1 or np.all(self.maxs[:-1] == self.mins[1:]))

    @property
    def edges(self) -> np.ndarray:
        """Axis edges: a flat array when continuous, else ``(nbins, 2)`` bounds."""
        if self.is_continuous:
            edges = np.concatenate((self.mins[:1], self.maxs))
        else:
            edges = np.column_stack((np.asarray(self.mins), np.asarray(self.maxs)))
        units = getattr(self.mins, "units", None)
        return SimArray(np.asarray(edges), units=units) if units is not None else edges

    @property
    def annulus_area(self) -> np.ndarray:
        """Per-bin annulus area ``π(max² − min²)`` regardless of axis alias.

        Notes
        -----
        For projected radial bounds a and b the area is pi (b-a)(b+a)
        in squared axis units. This formula assumes complete circles and does
        not check the coordinate. Use measure to respect a registered geometry.

        Examples
        --------
        >>> import numpy as np
        >>> from pynbodyext.calculate import BinAxis
        >>> axis = BinAxis("rxy", "rxy", np.array([1.0, 2.0]), np.array([2.0, 4.0]))
        >>> np.testing.assert_allclose(axis.annulus_area, np.pi * np.array([3, 12]))
        """
        low, high = self._bounds()
        return np.pi * (high - low) * (high + low)

    @property
    def shell_volume(self) -> np.ndarray:
        """Per-bin spherical shell volume ``4/3 π(max³ − min³)`` regardless of axis alias.

        Notes
        -----
        For physical radial bounds a and b this is the volume of a full
        spherical shell, (4 pi / 3)(b-a)(b²+ab+a²), in cubed axis units.
        Use the observed solid angle separately for partial coverage.

        Examples
        --------
        >>> import numpy as np
        >>> from pynbodyext.calculate import BinAxis
        >>> axis = BinAxis("r", "r", np.array([0.0]), np.array([2.0]))
        >>> np.testing.assert_allclose(axis.shell_volume, [32 * np.pi / 3])
        """
        low, high = self._bounds()
        return (4.0 / 3.0) * np.pi * (high - low) * (high**2 + high * low + low**2)

    @property
    @query_form("axes", "measures")
    def measure(self) -> np.ndarray:
        """Resolve the physical measure per bin using axis aliases, field names and default geometry.

        Notes
        -----
        An axis resolves registered overrides by alias, then field name. With no override, rxy and R use
        annular area, r uses spherical shell volume, and other axes use width. Grid density divides by
        the product of effective axis measures. Use annulus_area or shell_volume to
        request a specific formula independently of the axis alias.

        Examples
        --------
        >>> import numpy as np
        >>> from pynbodyext.calculate import BinAxis
        >>> a = BinAxis("r", "r", np.array([1.0]), np.array([2.0]))
        >>> np.testing.assert_allclose(a.measure, [4 * np.pi * (8 - 1) / 3])
        """
        alias = self.alias
        prop_str = self.prop if isinstance(self.prop, str) else ""

        if alias in AXIS_MEASURES:
            return AXIS_MEASURES[alias](self)

        if prop_str and prop_str in AXIS_MEASURES:
            return AXIS_MEASURES[prop_str](self)

        if alias in {"rxy", "R"} or prop_str in {"rxy", "R"}:
            return self.annulus_area
        if alias == "r" or prop_str == "r":
            return self.shell_volume

        return self.widths

    @classmethod
    def register_axis_measure(
        cls, alias: str, func: Callable[[BinAxis], np.ndarray], *, overwrite: bool = False
    ) -> None:
        """Set the default physical measure for a coordinate alias or field name.

        Parameters
        ----------
        alias : str
            Axis alias or string coordinate name to match.
        func : callable
            Function of one BinAxis returning a physical measure per interval.
        overwrite : bool, default False
            Permit replacement. Duplicates otherwise raise KeyError.

        Returns
        -------
        None
            Registration updates the process-wide axis measure registry.

        See Also
        --------
        BinAxis.register_measure_type : Define a measure for explicit assignment.

        Notes
        -----
        The axis looks up its alias before its string property. Registered matches
        take precedence over the built-in geometry defaults. Density divides by
        the physical measure, so the function must return the correct units.

        Examples
        --------
        For a radial coordinate sampled over half a disc, register half the full
        annular area once in a fresh process.

        >>> import numpy as np
        >>> from pynbodyext.calculate.bins import BinAxis
        >>> BinAxis.register_axis_measure("example_half_disc", lambda a: a.annulus_area / 2)
        >>> axis = BinAxis("example_half_disc", "rxy", np.array([0]), np.array([2]))
        >>> np.testing.assert_allclose(axis.measure, [2 * np.pi])
        """
        _register_axis_measure(alias, func, overwrite=overwrite)

    @classmethod
    def register_measure_type(
        cls, name: str, func: Callable[[BinAxis], np.ndarray], *, overwrite: bool = False
    ) -> None:
        """Register a named physical measure for explicit assignment to a grid axis.

        Parameters
        ----------
        name : str
            Measure identifier in the process-wide registry.
        func : callable
            Function of a BinAxis returning one physical measure per interval.
        overwrite : bool, default False
            Permit replacement. Duplicates otherwise raise KeyError.

        Returns
        -------
        None
            The new type is available to BinAxisAccessor.set_measure_type.

        See Also
        --------
        BinAxis.register_axis_measure : Associate a measure with a coordinate directly.

        Notes
        -----
        Registration makes a measure available alongside spherical_shell, annulus
        and linear. Assign it to a live grid through its axes accessor. Replacing
        the function notifies live results to invalidate dependent density entries.

        Examples
        --------
        Use a stellar snapshot sim with masses [1, 3, 5] Msol at x coordinates
        [0.25, 0.75, 1.5] kpc. Register the example once. Two identical samples
        contribute to the effective path length in each interval.

        >>> import numpy as np
        >>> from pynbodyext.calculate.bins import Bin1D, BinAxis
        >>> BinAxis.register_measure_type("example_double_width", lambda a: 2 * a.widths)
        >>> grid = Bin1D("x", edges=[0, 1, 2])(sim)
        >>> grid.axes.set_measure_type("x", "example_double_width")
        >>> np.testing.assert_allclose(grid["density"].in_units("Msol kpc^-1"), [2, 2.5])
        """
        _register_measure_type(name, func, overwrite=overwrite)

    def __getattr__(self, name: str) -> Any:
        prop_func = AXIS_PROPERTIES.get(name)
        if prop_func is not None:
            return prop_func(self)
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    def assign(self, values: Any) -> tuple[np.ndarray, np.ndarray]:
        """Assign each coordinate to a bin and return indices and a validity mask, using -1 for misses."""
        arr = np.asarray(values)
        if arr.ndim != 1:
            raise ValueError(f"axis {self.alias!r} values must be one-dimensional.")

        mins = np.asarray(self.mins)
        maxs = np.asarray(self.maxs)
        if np.ma.is_masked(values):
            present = ~np.ma.getmaskarray(values)
            labels = np.full(len(arr), -1, dtype=int)
            labels[present], _ = assign_intervals(arr[present], mins, maxs, include_rightmost=self.include_rightmost)
            return labels, labels >= 0
        return assign_intervals(arr, mins, maxs, include_rightmost=self.include_rightmost)


class BinMeasureResolver:
    """Per-instance axis-measure overrides resolved against the global measure registries.

    An override applies to one axis. Other axes keep inheriting from the
    selection's parent, including later changes to the parent's measures.
    """

    def __init__(self, inherited: Callable[[BinAxis], np.ndarray] | None = None) -> None:
        self._overrides: dict[str, str] = {}
        self._inherited = inherited

    @property
    def _has_overrides(self) -> bool:
        return bool(self._overrides)

    def resolve(self, axis: BinAxis) -> np.ndarray:
        """Apply the registered override for this axis or use its default bin measure."""
        type_name = self._overrides.get(axis.alias)
        if type_name is not None:
            func = AXIS_MEASURE_TYPES.get(type_name)
            if func is not None:
                return func(axis)
        return axis.measure if self._inherited is None else self._inherited(axis)

    def set(self, alias: str, type_name: str | None) -> None:
        """Set an axis measure override or remove it by passing None."""
        if type_name is None:
            self._overrides.pop(alias, None)
        else:
            self._overrides[alias] = type_name

    def get(self, alias: str) -> str | None:
        """Return the measure type override for an axis alias, if present."""
        return self._overrides.get(alias)


register_annotation_names(BinAxis=BinAxis)
