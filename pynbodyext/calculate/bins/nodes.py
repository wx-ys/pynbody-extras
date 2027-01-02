"""Calculator nodes for 1-D / N-D binning.

This module defines :class:`Bin1D` (a single binning axis) and :class:`BinND`
(a Cartesian product of :class:`Bin1D` axes).  They are :class:`CalculatorBase`
subclasses, so they compose with the rest of the calculator framework via
``@`` (join axes), ``with_active``, ``.run``/``.__call__``, and the scoped
transform/filter helpers.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable  # noqa: TC003 - public annotations
from typing import TYPE_CHECKING, Any, ClassVar, Generic, Self, TypeVar, cast, overload

import numpy as np
from numpy.typing import ArrayLike  # noqa: TC002 - public annotations
from pynbody.array import SimArray  # noqa: TC002 - public annotations

import pynbodyext.calculate.bins as _bins  # noqa: TC001 - resolve SavedBins in runtime annotations
from pynbodyext._assembly import resolve_post as _resolve_post
from pynbodyext.calculate.nodes.base import CalculatorBase
from pynbodyext.calculate.nodes.post import BoundPost, PostNamespace
from pynbodyext.calculate.nodes.postprocessors import PostprocessorBase
from pynbodyext.calculate.params.fields import Param, declarative_dependencies, record_init_value
from pynbodyext.calculate.result.enums import BuiltinKinds, NodeKind
from pynbodyext.util._integers import as_integer
from pynbodyext.util._type import UnitLike  # noqa: TC001 - runtime annotations
from pynbodyext.util.arrays import boundary_values

from ._adapters import fields as _fields
from ._scope import uses_transform
from .arrays import Field1D, Field2D, Field3D, _FieldT
from .axes import AxisPropertyFunc, BinAxis, register_bin_algorithm
from .columns import ColumnKey, PerBin, measured_column, projection
from .extensions import BinQuery, _uses_inverse_cdf, describe, encode_key, query_method, same_key, validate_query_init
from .registries import DEFAULT_REGISTRY
from .result import BinNDResult
from .science import ScienceQueries

__catalog_system__ = "binnd"

if TYPE_CHECKING:
    from pynbodyext.calculate.runtime.context import ExecutionContext
    from pynbodyext.calculate.runtime.input import NodeInput
    from pynbodyext.calculate.runtime.runtime import CalcRuntime

    from .executor import BinExecutor
    from .images import ImagePlan
    from .kinematics import KinematicsResult
    from .profiles import GridProfilePlan, ProfilePlan
    from .volumes import VolumePlan
else:
    from typing import ForwardRef

    ImagePlan = ForwardRef("_fields.image_plan_type()")
    KinematicsResult = ForwardRef("_fields.kinematics_type()")
    ProfilePlan = ForwardRef("_fields.profile_plan_type()")
    GridProfilePlan = ForwardRef("_fields.grid_profile_plan_type()")
    VolumePlan = ForwardRef("_volume_plan_type()")


def _volume_plan_type() -> type[VolumePlan]:
    from .volumes import VolumePlan

    return VolumePlan


TBinNode = TypeVar("TBinNode", bound="_BinNodeBase")


def _active_keys(keys: Iterable[Any]) -> tuple[Any, ...]:
    if isinstance(keys, (str, BinQuery, PerBin, CalculatorBase)):
        keys = (keys,)
    active: list[Any] = []
    for key in keys:
        if isinstance(key, PerBin):
            active.extend(projection(key))
        else:
            active.append(encode_key(key))
    return tuple(active)


def _same_request(first: Any, second: Any) -> bool:
    if isinstance(first, CalculatorBase) or isinstance(second, CalculatorBase):
        return (
            isinstance(first, CalculatorBase)
            and isinstance(second, CalculatorBase)
            and first._checked_signature().hash == second._checked_signature().hash
        )
    return same_key(first, second)


class QueryFactories(ScienceQueries):
    """Construct field descriptions without executing the grid."""

    def __init__(self, axes: tuple[Bin1D, ...]) -> None:
        self._axes = axes

    def names(self) -> list[str]:
        """Suggest derived keys compatible with the declared axes.

        Callbacks that inspect a particle family or a live grid are only
        evaluated by the result's catalogue after measurement.
        """
        return [name for name in DEFAULT_REGISTRY.derived_keys() if self.describe(name)["available"]]

    def describe(self, key: str | BinQuery[Any]) -> dict[str, Any]:
        """Check declared geometry only.

        Particle-dependent conditions require a live result.
        """
        info = describe(key)
        spec = DEFAULT_REGISTRY.definition(key if isinstance(key, str) else key.name)
        info["available"] = spec is None or spec.matches(tuple(axis.prop for axis in self._axes))
        return info


@PostprocessorBase.dataclass
class FieldJob(PostprocessorBase[_FieldT], Generic[_FieldT]):
    """Select a detached field from a measured bin result.

    Parameters
    ----------
    key : object
        Encoded field expression produced by indexing a bin plan.
    source : BinND
        Upstream calculator supplying the requested grid.

    Returns
    -------
    field array
        Detached column preserving grid dimensions and units.

    See Also
    --------
    CurveJob : Bind one-dimensional profiles.
    MapJob : Use a two-dimensional map for image processing.

    Notes
    -----
    Index the plan before execution to include the field in the saved recipe.
    The volume adapter requires a three-dimensional source.

    Examples
    --------
    >>> import pynbody
    >>> from pynbodyext.calculate import Bin1D
    >>> sim = pynbody.new(star=3)
    >>> sim["pos"].units, sim["mass"].units = "kpc", "Msol"
    >>> sim["pos"][:, 0] = [0.5, 1.5, 2.5]
    >>> sim["mass"][:] = [2.0, 4.0, 6.0]
    >>> x = Bin1D("x", 0, 3, 3)
    >>> import numpy as np
    >>> total = x["mass.sum"](sim)
    >>> np.testing.assert_allclose(total.in_units("Msol"), [2, 4, 6])
    """

    signature_name = "pynbodyext.calculate.FieldJob"
    _source_method = staticmethod(query_method)
    _validate_recipe_init = staticmethod(validate_query_init)

    key: Any

    def process(self, value: Any) -> _FieldT:
        """Detach the field selected by the decoded query from its measured grid."""
        from .archive import detach_field

        return cast("_FieldT", detach_field(measured_column(value, self.key)))

    @property
    def volume(self: FieldJob[Field3D]) -> VolumePlan:
        """Bind the Cartesian adapter without changing the field recipe."""
        if not isinstance(self.source, BinND) or len(self.source.axes_specs) != 3:
            raise AttributeError("volume requires a three-dimensional field.")
        return _resolve_post("value.volume_plan")()(self)


class CurveJob(FieldJob[Field1D]):
    """Select one 1-D grid column for a detached profile workflow.

    Use square brackets on a bin plan. This binds a source and an encoded
    key and keeps the selection in the calculator signature.

    Parameters
    ----------
    key : object
        Serialized field request constructed by indexing the bin plan.
    source : calculator
        Upstream 1-D grid plan, supplied by keyword.

    Returns
    -------
    Field1D
        The detached field in bin order under .run(sim).value.

    See Also
    --------
    Bin1D : Define physical boundaries.
    ProfilePlan : Retain curve coordinates for fitting.

    Notes
    -----
    Field selection detaches an already measured column. Choose an
    additive query such as mass.sum for a mass budget, and normalize by
    the bin measure separately when a density is required.

    Examples
    --------
    >>> import pynbody
    >>> from pynbodyext.calculate import Bin1D
    >>> sim = pynbody.new(star=3)
    >>> sim["pos"].units, sim["mass"].units = "kpc", "Msol"
    >>> sim["pos"][:, 0] = [0.5, 1.5, 2.5]
    >>> sim["mass"][:] = [2.0, 4.0, 6.0]
    >>> x = Bin1D("x", 0, 3, 3)
    >>> job = x["mass.sum"]
    >>> assert job(sim).shape == (3,)
    """

    signature_name = "pynbodyext.calculate.CurveJob"

    @property
    def profile(self) -> ProfilePlan:
        """Plan conversion of the measured one-dimensional field to a profile."""
        return _resolve_post("value.as_profile")()(self)


class MapJob(FieldJob[Field2D]):
    """Select one 2-D grid column for a detached image workflow.

    Use square brackets on a bin plan. This binds a source and an encoded
    key and keeps the selection in the calculator signature.

    Parameters
    ----------
    key : object
        Serialized field request constructed by indexing the bin plan.
    source : calculator
        Upstream 2-D grid plan, supplied by keyword.

    Returns
    -------
    Field2D
        The detached field in bin order under .run(sim).value.

    See Also
    --------
    Bin1D : Define physical boundaries.
    ImagePlan : Adapt x, y bins to row y, column x.

    Notes
    -----
    Field selection detaches an already measured column. Choose an
    additive query such as mass.sum for a mass budget, and normalize by
    the bin measure separately when a density is required.

    Examples
    --------
    >>> import pynbody
    >>> from pynbodyext.calculate import Bin1D
    >>> sim = pynbody.new(star=3)
    >>> sim["pos"].units, sim["mass"].units = "kpc", "Msol"
    >>> sim["pos"][:, 0] = [0.5, 1.5, 2.5]
    >>> sim["mass"][:] = [2.0, 4.0, 6.0]
    >>> x = Bin1D("x", 0, 3, 3)
    >>> job = (x @ Bin1D("y", -1, 1, 2))["mass.sum"]
    >>> assert job(sim).shape == (3, 2)
    """

    signature_name = "pynbodyext.calculate.MapJob"

    @property
    def post(self) -> PostNamespace:
        """Bind a registered field operation before measuring the map."""
        return PostNamespace.for_field(self)

    def covering_fraction(
        self, threshold: Any, radial_edges: Any, *, mask: Any = None, pa_deg: float = 0.0, half_angle_deg: float = 90.0
    ) -> BoundPost[dict[str, SimArray]]:
        """Measure coverage on the selected column-density map in bin order."""
        return self.post.covering_fraction(
            threshold=threshold, radial_edges=radial_edges, mask=mask, pa_deg=pa_deg, half_angle_deg=half_angle_deg
        )

    @property
    def image(self) -> ImagePlan:
        """Plan conversion of the two-dimensional field to an oriented image."""
        return _resolve_post("value.as_image")()(self)


class _BinNodeBase(CalculatorBase[BinNDResult[_FieldT], BinNDResult[_FieldT]], Generic[_FieldT]):
    __iter__ = None
    _validate_recipe_init = staticmethod(validate_query_init)

    @property
    def queries(self) -> QueryFactories:
        """Access query factories configured for the axes in this recipe."""
        return QueryFactories(self._axes_for_concat())

    def select(self, *keys: ColumnKey, **named: ColumnKey) -> BoundPost[_bins.SavedBins[_FieldT]]:
        """Select fields and named scalar calculators together before restoring the frame."""
        from .archive import select_columns

        return select_columns(self, keys, named)

    def conditional(
        self,
        axis: int | str,
        *,
        field: str = "mass.sum",
        threshold: Any = None,
        per_dex: bool = False,
        numerator: str | None = None,
    ) -> BoundPost[dict[str, Any]]:
        """Compute a conditional distribution from sums on this grid."""
        op = _resolve_post("value.conditional")(axis, field, threshold, per_dex, numerator)
        return op(self.select(*op.requires))

    def _with_queries(self, keys: Iterable[Any]) -> Self:
        active = list(self.active)
        for key in _active_keys(keys):
            if not any(_same_request(key, previous) for previous in active):
                active.append(key)
        return self.with_active(active)

    @overload
    def __getitem__(self: _BinNodeBase[Field1D], key: ColumnKey) -> CurveJob: ...
    @overload
    def __getitem__(self: _BinNodeBase[Field2D], key: ColumnKey) -> MapJob: ...
    @overload
    def __getitem__(self, key: ColumnKey) -> FieldJob[_FieldT]: ...
    def __getitem__(self, key: ColumnKey) -> FieldJob[Any]:
        """Build a field job for the selected query, specialized for one- or two-dimensional grids."""
        _, encoded = projection(key)
        source = self._with_queries((key,))
        size = len(self._axes_for_concat())
        cls: type[FieldJob[Any]] = CurveJob if size == 1 else MapJob if size == 2 else FieldJob
        return cls(encoded, source=cast("Any", source))

    kind: ClassVar[NodeKind] = BuiltinKinds.BINND
    active: tuple[Any, ...] = Param.static(default=(), kw_only=True)

    def _repr_group(self) -> tuple[str, int] | None:
        return ("active", len(self.active)) if self.active else None

    @property
    def _bin_query_version(self) -> int | None:
        """Version the affected reductions and isolated frames within a saved query."""
        if any(_uses_inverse_cdf(key) for key in self.active):
            return 4
        if isinstance(self, Bin1D) and any(uses_transform(dep) for dep in self._own_dependencies()):
            # A temporary coordinate or bound transform used to leak into the next measurement.
            return 3
        if not self.active:
            return None
        if any(isinstance(key, CalculatorBase) and uses_transform(key) for key in self.active):
            return 3
        for key in self.active:
            if isinstance(key, str) and (key == "count" or ("@" not in key and key.endswith((".sum", ".density")))):
                continue
            return 2
        return 1

    def _own_dependencies(self) -> list[CalculatorBase[Any, Any]]:
        raise NotImplementedError

    def _axes_for_concat(self) -> tuple[Bin1D, ...]:
        raise NotImplementedError

    def _check_axis_scope(self) -> None:
        if not self.scope.is_empty:
            raise ValueError("Combine unscoped axes first, then apply filters and transforms to the complete grid.")

    def _executor(self) -> BinExecutor:
        from .executor import BinExecutor

        return BinExecutor(self)

    def execute(self, ctx: ExecutionContext, input: NodeInput) -> BinNDResult:
        """Resolve the geometry once on the already scoped particle view."""
        return self._executor().execute(ctx, input)

    @staticmethod
    def register_bin_algorithm(name: str, func: Any = None, *, overwrite: bool = False) -> Any:
        """Register a custom bin-edge algorithm for this node family.

        Resolves to :func:`pynbodyext.calculate.bins.axes.register_bin_algorithm`.
        The algorithm is ``f(values, nbins, vmin, vmax) -> ndarray`` returning
        ``nbins + 1`` monotonic edges.

        Parameters
        ----------
        name : str
            Key used by ``Bin1D(mode=...)``.
        func : callable, optional
            The algorithm; omit to use as a decorator.
        overwrite : bool, default: False
            Whether to replace an existing algorithm.

        Returns
        -------
        callable
            The algorithm (direct call) or a decorator.

        Examples
        --------
        >>> import numpy as np
        >>> @Bin1D.register_bin_algorithm("centroid_edges", overwrite=True)
        ... def centroid_edges(values, nbins, vmin, vmax):
        ...     return np.linspace(vmin, vmax, nbins + 1)
        >>> bins = Bin1D("r", vmin=0, vmax=6, nbins=3, mode="centroid_edges")(sim)
        """
        return register_bin_algorithm(name, func, overwrite=overwrite)

    register_algorithm = register_bin_algorithm

    @staticmethod
    def register_axis_property(
        name: str | AxisPropertyFunc, func: AxisPropertyFunc | None = None, *, overwrite: bool = False
    ) -> AxisPropertyFunc | Callable[[AxisPropertyFunc], AxisPropertyFunc]:
        """Register a dynamic axis property accessible as ``bins.axes.<name>``.

        The property function receives a :class:`BinAxis` and returns an array
        shaped like the axis (``len == nbins``).  Resolves to
        :meth:`BinAxis.register_property`.

        Parameters
        ----------
        name : str
            Property name (attribute/``dir`` key on the axis accessor).
        func : callable, optional
            ``f(axis) -> array``; omit to use as a decorator.
        overwrite : bool, default: False
            Whether to replace an existing property.

        Returns
        -------
        callable
            The property function or a decorator.

        Examples
        --------
        >>> @Bin1D.register_axis_property("midpoint", overwrite=True)
        ... def midpoint(axis):
        ...     return axis.mins + 0.5 * axis.widths
        >>> bins.axes.r.midpoint.tolist()
        [1.0, 3.0, 5.0]
        """
        return BinAxis.register_property(cast("Any", name), cast("Any", func), overwrite=overwrite)

    axis_property = register_axis_property

    @staticmethod
    def register_derived(
        fn: Callable[[Any], Any] | str | None = None,
        *,
        name: str | None = None,
        scope: str = "derived",
        condition: Callable[[Any], bool] | None = None,
        allow_sph: bool = False,
        overwrite: bool = False,
    ) -> Callable[[Any], Any] | Callable[[Callable[[Any], Any]], Callable[[Any], Any]]:
        """Register a derived per-bin property on this node's results.

        Equivalent to ``BinNDResult.derived``.  The decorated function receives
        the :class:`BinNDResult` (or its data model) and returns a per-bin array.
        A ``condition`` (e.g. ``has_axis({"x"})``) gates availability.

        Parameters
        ----------
        fn : callable or str, optional
            The function (or name when used as a factory).
        name : str, optional
            Registration name (defaults to ``fn.__name__``).
        scope : {"derived", "geometry", "particles"}, default: "derived"
            Query scope.
        condition : callable, optional
            ``lambda result -> bool`` gating availability.
        allow_sph : bool, default: False
            Whether :attr:`~.result.BinNDResult.sph_render` may answer this
            property as well — set it for a per-cell function of the quantities
            it reads, which is then evaluated against smoothed queries.
        overwrite : bool, default: False
            Whether to replace an existing property.

        Examples
        --------
        >>> import numpy as np
        >>> @Bin1D.derived("x_span", condition=has_axis({"x"}), overwrite=True)
        ... def x_span(result):
        ...     axis = result.find_axis({"x"})
        ...     return np.full(result.nbins, float(axis.maxs[-1] - axis.mins[0]))
        >>> "x_span" in Bin1D("x", vmin=0, vmax=6, nbins=3)(sim).keys()
        True
        """
        return BinNDResult.register_derived(
            cast("Any", fn),
            name=cast("Any", name),
            scope=scope,
            condition=condition,
            allow_sph=allow_sph,
            overwrite=overwrite,
        )

    derived = register_derived

    def declared_dependencies(self) -> list[CalculatorBase[Any, Any]]:
        """Collect the bin recipe's own dependencies and any calculators in its eager queries."""
        deps = self._own_dependencies()
        for key in self.active:
            if isinstance(key, CalculatorBase):
                deps.append(key)
        return deps

    @overload
    def __matmul__(self: _BinNodeBase[Field1D], other: Bin1D) -> BinND[Field2D]: ...
    @overload
    def __matmul__(self: _BinNodeBase[Field2D], other: Bin1D) -> BinND[Field3D]: ...
    @overload
    def __matmul__(self: _BinNodeBase[Field1D], other: BinND[Field2D]) -> BinND[Field3D]: ...
    @overload
    def __matmul__(self, other: object) -> BinND[Any]: ...
    def __matmul__(self, other: object) -> BinND[Any]:
        """Compose axes into an :class:`BinND` product (``@`` operator).

        Examples
        --------
        >>> bins = Bin1D("x", vmin=0, vmax=6, nbins=3) @ Bin1D("y", vmin=0, vmax=3, nbins=3)
        >>> bins(sim).shape_bins
        (3, 3)
        """
        if isinstance(other, (Bin1D, BinND)):
            # Check before flattening. A nested product has its own scope
            # which is absent from the individual axes.
            self._check_axis_scope()
            other._check_axis_scope()
            return BinND((*self._axes_for_concat(), *other._axes_for_concat()), active=(*self.active, *other.active))
        return NotImplemented

    def with_active(self: TBinNode, keys: Iterable[Any]) -> TBinNode:
        """Replace the ordered queries measured in the run's coordinate frame.

        These queries are part of the calculator signature. Their measured values
        remain available after reversion, when new particle reads would mix frames.

        Parameters
        ----------
        keys : iterable
            Field names, typed queries, calculators, per_bin requests or callables.

        Returns
        -------
        Bin1D or BinND
            A copy of this node with ``active`` queries set.

        Examples
        --------
        >>> calc = Bin1D("x", vmin=0, vmax=6, nbins=3).with_active(["count", "mass.sum"])
        >>> result = calc(sim)
        >>> result.cache.report()["queries"] >= 1
        True
        """
        return self._clone(active=_active_keys(keys))

    def public_value(self, value: BinNDResult) -> BinNDResult:
        """Expose the live bin result directly as the public value."""
        return value

    def transform(self, transform: Any, revert: bool = True) -> Self:
        """Bind a transform and warn when reversion can change the frame seen by later bin queries."""
        if revert:
            self.warning(
                f"{type(self).__name__} applies transform {transform} with revert=True. "
                "After reversion, new particle measurements would use the original untransformed data "
                "and are rejected. Request columns in this frame with select or with_active."
            )
        return super().transform(transform, revert=revert)


@CalculatorBase.dataclass
class Bin1D(_BinNodeBase[Field1D]):
    """Define one particle binning axis and its requested measurements.

    Parameters
    ----------
    prop : str, callable or calculator
        Snapshot field or operation returning one coordinate per selected
        particle.
    vmin, vmax : scalar, unit-like or calculator, optional
        Range of the generated edges, inferred from finite extrema when omitted.
        Bare numbers use the field units. Unit strings such as "30 kpc" are
        converted to those units. A calibrated limit uses its own a and h
        before conversion to the active frame.
    nbins : int, callable or calculator, optional
        Positive interval count, required when generating edges.
    mode : str or callable, default "linear"
        Edge algorithm, including linear, lin, log, equaln, quantile and
        registered names.
    edges : array-like or calculator, optional
        Strictly increasing contiguous boundaries in current field units and
        calibration. Do not combine with range, count or interval pairs.
    lows, highs : array-like or calculator, optional
        Paired lower and upper boundaries for explicit intervals, including gaps.
        Use in place of edges or a generated range.
    alias : str, optional
        Name for access through grid.axes. Defaults to a field name or a generated
        dimension label.
    include_rightmost : bool, default True
        Include the last upper boundary in the final interval.
    out_of_range : {"drop"}
        Exclude values outside the intervals.
    units : unit-like, optional
        Axis unit metadata.
    active : sequence of str or BinQuery, optional
        Columns to materialize at execution, for instance before saving or
        reverting a temporary transform. Other columns are queried on demand.

    Returns
    -------
    BinNDResult
        .run(sim).value is the live one-dimensional grid. A scalar query such as
        "mass.sum" gives a Field1D aligned with the bins.

    Raises
    ------
    ValueError
        Construction requires exactly one of a positive bin count, explicit
        edges or paired lows and highs. Only generated bins accept vmin and
        vmax. Deferred counts and field-dependent bounds are checked at run time.

    See Also
    --------
    BinND : Combine several axis specifications into a product grid.

    Notes
    -----
    Each bin includes its lower edge and excludes its upper edge except for the
    optional final boundary. Nonfinite coordinates and gaps have no membership.
    Equal-count edges depend on the selected sample, so filtering before binning
    can change the grid.

    Use the current position units for explicit Cartesian boundaries. Logarithmic
    edges require a positive minimum. Repeated sample quantiles can create
    coincident edges and raise ValueError. Use fewer bins or explicit intervals
    when coordinates have many ties.

    Build a product with @ or read a query on the plan to make a calculator.
    Reading the same query after evaluation returns measured data.

    Examples
    --------
    Use a stellar snapshot sim at x = [0.25, 0.75, 1.5] kpc with y = z = 0.5 kpc
    and masses [1, 3, 5] Msol.

    >>> import numpy as np
    >>> from pynbodyext.calculate.bins import Bin1D
    >>> axis = Bin1D("x", 0, "2 kpc", 2)
    >>> bins = axis(sim)
    >>> np.testing.assert_array_equal(bins["count"], [2, 1])
    >>> np.testing.assert_allclose(bins["mass.sum"].in_units("Msol"), [4, 5])
    >>> fixed = Bin1D("x", edges=[0, 1, 2])
    >>> np.testing.assert_array_equal(fixed["count"](sim), bins["count"])
    """

    signature_name = "pynbodyext.calculate.Bin1D"
    signature_version = 2

    # Editors outside this project do not load the calculator Param plugin.
    if TYPE_CHECKING:
        prop: str | Callable[..., Any] | CalculatorBase[Any, Any]
        vmin: float | UnitLike | CalculatorBase[Any, Any] | None = None
        vmax: float | UnitLike | CalculatorBase[Any, Any] | None = None
        nbins: int | CalculatorBase[Any, Any] | None = None
    else:
        prop: Param[Any]
        vmin: Param[float | UnitLike | None] = Param(default=None)
        vmax: Param[float | UnitLike | None] = Param(default=None)
        nbins: Param[int | None] = Param(default=None)

    mode: str = Param.static(default="linear", kw_only=False)
    if TYPE_CHECKING:
        edges: Any = Param.static(default=None, kw_only=True)
        lows: Any = Param.static(default=None, kw_only=True)
        highs: Any = Param.static(default=None, kw_only=True)
    else:
        edges: Param[Any | None] = Param(default=None, kw_only=True)
        lows: Param[Any | None] = Param(default=None, kw_only=True)
        highs: Param[Any | None] = Param(default=None, kw_only=True)
    alias: str | None = Param.static(default=None, kw_only=True)
    include_rightmost: bool = Param.static(default=True, kw_only=True)
    out_of_range: str = Param.static(default="drop", kw_only=True)
    units: Any | None = Param.static(default=None, kw_only=True)

    def __post_init__(self) -> None:
        if self.out_of_range != "drop":
            raise ValueError("The only supported out_of_range policy is 'drop'.")
        self._check_axis_definition()
        if self.nbins is not None and not self.has_dynamic_param("nbins"):
            as_integer(self.nbins, "nbins")
        for name in ("edges", "lows", "highs", "vmin", "vmax"):
            raw = getattr(self, name)
            value = boundary_values(raw, name)
            if value is not raw:
                setattr(self, name, value)
                record_init_value(self, name, value)
        self.active = _active_keys(self.active)
        record_init_value(self, "active", self.active)

    def _check_axis_definition(self) -> None:
        """Check the declared geometry without resolving any particle-dependent values."""
        generated = any(x is not None for x in (self.vmin, self.vmax, self.nbins))
        paired = self.lows is not None or self.highs is not None
        if self.edges is not None:
            if generated:
                raise ValueError("edges cannot be mixed with vmin/vmax/nbins.")
            if paired:
                raise ValueError("edges cannot be mixed with lows/highs.")
        elif paired:
            if generated:
                raise ValueError("lows/highs cannot be mixed with vmin/vmax/nbins.")
            if self.lows is None or self.highs is None:
                raise ValueError("lows and highs must be provided together.")
        elif self.nbins is None:
            raise ValueError("nbins is required when edges or lows/highs are not provided.")

    def _repr_graph_rows(self) -> list[tuple[str, Any]]:
        rows = super()._repr_graph_rows()
        if isinstance(self.prop, str):
            rows.append(("prop", self.prop[:64]))
        if isinstance(self.nbins, int):
            rows.append(("nbins", self.nbins))
        return rows

    def _repr_init_text(self) -> str:
        """Name supplied options so an inferred range doesn't need positional placeholders."""
        from pynbodyext.calculate.result.signature import calculator_parameter_rows

        parts = []
        for key, value, default in calculator_parameter_rows(self):
            if default:
                continue
            text = value if len(value) <= 64 else value[:61] + "..."
            parts.append(text if key == "prop" else f"{key}={text}")
        return ", ".join(parts)

    def _own_dependencies(self) -> list[CalculatorBase[Any, Any]]:
        return declarative_dependencies(self)

    def _axes_for_concat(self) -> tuple[Bin1D, ...]:
        return (self,)

    @property
    def profile(self) -> GridProfilePlan:
        """Access profile planning operations on this single-axis bin recipe."""
        return _fields.grid_profile_plan_type()(self)


@CalculatorBase.dataclass
class BinND(_BinNodeBase[_FieldT]):
    """Build an ordered product of particle binning axes.

    Parameters
    ----------
    axes_specs : tuple of Bin1D
        At least one axis in storage order, last dimension varying fastest.
    active : sequence of str or BinQuery, optional
        Columns to materialize at execution, for instance before saving or
        reverting a temporary transform. Other columns are queried on demand.

    Returns
    -------
    BinNDResult
        .run(sim).value gives one live grid with shape_bins equal to the ordered
        tuple of interval counts. Scalar fields retain that order.

    See Also
    --------
    Bin1D : Define field units, edges and interval membership.

    Notes
    -----
    The expression x @ y builds a two-axis plan. A particle contributes only if it
    has a valid interval on every axis. A Cartesian map has shape (nx, ny) in bin
    order. Use the selected Field2D.image for row and column order.

    An explicit nonempty active list applies to the product. Otherwise active
    requests from the component plans are collected on the product grid.

    Examples
    --------
    Use a stellar snapshot sim at x = [0.25, 0.75, 1.5] kpc with y = z = 0.5 kpc
    and masses [1, 3, 5] Msol.

    >>> import numpy as np
    >>> from pynbodyext.calculate.bins import BinND, Bin1D
    >>> x = Bin1D("x", edges=[0, 1, 2])
    >>> y = Bin1D("y", edges=[0, 1])
    >>> plan = BinND((x, y), active=("count",))
    >>> grid = plan(sim)
    >>> assert grid.shape_bins == (2, 1)
    >>> np.testing.assert_array_equal(grid["count"], [[2], [1]])
    >>> np.testing.assert_allclose((x @ y)["mass.sum"](sim), [[4], [5]])
    """

    signature_name = "pynbodyext.calculate.BinND"

    axes_specs: tuple[Bin1D, ...]

    def kinematics(
        self: BinND[Field2D],
        *,
        weight_field: str = "mass",
        band: str | None = None,
        systemic_velocity: float | str = 0.0,
        apertures: Any = (),
        axis_ratio: float = 1.0,
        pa_deg: float = 0.0,
        psf: ArrayLike | None = None,
        bin_num: ArrayLike | None = None,
    ) -> BoundPost[KinematicsResult]:
        """Measure the LOS velocity distribution, then optionally mix pixels and sum apertures."""
        from .kinematics import projected_kinematics

        result = projected_kinematics(
            self,
            weight_field=weight_field,
            band=band,
            systemic_velocity=systemic_velocity,
            apertures=apertures,
            axis_ratio=axis_ratio,
            pa_deg=pa_deg,
            psf=psf,
            bin_num=bin_num,
        )
        return cast("BoundPost[KinematicsResult]", result)

    def __post_init__(self) -> None:
        self.axes_specs = tuple(self.axes_specs)
        if not self.axes_specs:
            raise ValueError("BinND requires at least one axis.")
        for axis in self.axes_specs:
            if not isinstance(axis, Bin1D):
                raise TypeError("BinND expects individual Bin1D axes. Combine products with @.")
            axis._check_axis_scope()
        # A query belongs to the product grid. Keep just one copy in the
        # constructor state, including for BinND((x.with_active(...), y)).
        self.active = _active_keys(self.active) or tuple(key for axis in self.axes_specs for key in axis.active)
        self.axes_specs = tuple(axis.with_active(()) if axis.active else axis for axis in self.axes_specs)
        record_init_value(self, "active", self.active)
        record_init_value(self, "axes_specs", self.axes_specs)

    def _own_dependencies(self) -> list[CalculatorBase[Any, Any]]:
        return list(self.axes_specs)

    def _axes_for_concat(self) -> tuple[Bin1D, ...]:
        return self.axes_specs


def resolve_spherical_axis(runtime: CalcRuntime, name: str = "bins") -> BinAxis:
    """Resolve a spherical geometry parameter without building an unused membership table.

    A plain one-axis plan resolves its bounds on the active particle view. A
    named or recorded grid, explicit eager queries, scopes and custom nodes
    retain the usual dependency lifecycle. A live grid must share this frame.
    """
    from .axis_materializer import AxisMaterializer

    plan = getattr(runtime.node, name)
    if (
        type(plan) in (Bin1D, BinND)
        and plan.scope.is_empty
        and not plan.active
        and plan.name is None
        and plan.record_policy is None
        and len(plan._axes_for_concat()) == 1
    ):
        plan.check_input(runtime.sim)
        (spec,) = plan._axes_for_concat()
        if spec.prop != "r":
            raise ValueError(f"{name} must be a single spherical axis over r.")
        # Keep the same selection-observation path as executing the grid node.
        axis, _ = AxisMaterializer().materialize(
            spec, runtime.sim, ctx=runtime.ctx, input=runtime.input, edge_prefix=("init", name)
        )
    else:
        grid = runtime.node.resolve_dynamic_param(runtime.ctx, runtime.input, name)
        if not isinstance(grid, BinNDResult) or grid.ndim != 1:
            raise ValueError(f"{name} must be a single spherical axis over r.")
        if grid.sim is not runtime.sim:
            raise ValueError(f"{name} must use the same particle view.")
        grid.model.require_particle_frame()
        axis = grid.axes[0]
    if axis.prop != "r" or np.any(axis.mins < 0) or not np.isfinite(axis.maxs).all():
        raise ValueError(f"{name} must define finite nonnegative spherical radii.")
    if getattr(axis.mins, "units", None) is None:
        raise ValueError("Radial bins must have length units.")
    return axis


def Bin2D(x: Bin1D, y: Bin1D) -> BinND[Field2D]:
    """Product of two axes with the same signature as x @ y.

    Parameters
    ----------
    x, y : Bin1D
        One axis plan per dimension, in array order.

    Returns
    -------
    BinND
        A grid plan. Calling it materializes the bins on the active view.

    See Also
    --------
    Bin1D : Configure the coordinate, intervals and out-of-range policy.
    FieldJob : Select one labelled column for downstream operations.

    Notes
    -----
    Each cell is the intersection of its axis intervals. A sum in one cell
    adds only the particles assigned to all of its indices. Axis order is
    preserved when indexing the measured grid.

    Examples
    --------
    >>> import pynbody
    >>> from pynbodyext.calculate import Bin1D
    >>> sim = pynbody.new(star=3)
    >>> sim["pos"].units, sim["mass"].units = "kpc", "Msol"
    >>> sim["pos"][:, 0] = [0.5, 1.5, 2.5]
    >>> sim["mass"][:] = [2.0, 4.0, 6.0]
    >>> x = Bin1D("x", 0, 3, 3)
    >>> from pynbodyext.calculate import Bin2D
    >>> grid = Bin2D(x, Bin1D("y", -1, 1, 2))(sim)
    >>> assert grid["mass.sum"].shape == (3, 2)
    """
    return x @ y


def Bin3D(x: Bin1D, y: Bin1D, z: Bin1D) -> BinND[Field3D]:
    """Product of three axes with the same signature as x @ y @ z.

    Parameters
    ----------
    x, y, z : Bin1D
        One axis plan per dimension, in array order.

    Returns
    -------
    BinND
        A grid plan. Calling it materializes the bins on the active view.

    See Also
    --------
    Bin1D : Configure the coordinate, intervals and out-of-range policy.
    FieldJob : Select one labelled column for downstream operations.

    Notes
    -----
    Each cell is the intersection of its axis intervals. A sum in one cell
    adds only the particles assigned to all of its indices. Axis order is
    preserved when indexing the measured grid.

    Examples
    --------
    >>> import pynbody
    >>> from pynbodyext.calculate import Bin1D
    >>> sim = pynbody.new(star=3)
    >>> sim["pos"].units, sim["mass"].units = "kpc", "Msol"
    >>> sim["pos"][:, 0] = [0.5, 1.5, 2.5]
    >>> sim["mass"][:] = [2.0, 4.0, 6.0]
    >>> x = Bin1D("x", 0, 3, 3)
    >>> from pynbodyext.calculate import Bin3D
    >>> grid = Bin3D(x, Bin1D("y", -1, 1, 2), Bin1D("z", -1, 1, 4))(sim)
    >>> assert grid["mass.sum"].shape == (3, 2, 4)
    """
    return x @ y @ z
