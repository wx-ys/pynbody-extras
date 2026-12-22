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

from numpy.typing import ArrayLike  # noqa: TC002 - public annotations
from pynbody.array import SimArray  # noqa: TC002 - public annotations

from pynbodyext.calculate.nodes.base import CalculatorBase
from pynbodyext.calculate.nodes.post import BoundPost  # noqa: TC001 - resolve public return types
from pynbodyext.calculate.nodes.postprocessors import PostprocessorBase
from pynbodyext.calculate.params.fields import Param, declarative_dependencies, record_init_value
from pynbodyext.calculate.result.enums import BuiltinKinds, NodeKind
from pynbodyext.util._type import UnitLike  # noqa: TC001 - runtime annotations

from .archive import SavedBins, detach_field, select_columns
from .arrays import Field1D, Field2D, Field3D, _FieldT
from .axes import AxisPropertyFunc, BinAxis, register_bin_algorithm
from .conditional import Conditional
from .executor import BinExecutor
from .extensions import BinQuery, decode_key, describe, encode_key, same_key, validate_query_init
from .gas_maps import ColumnCoverage
from .images import AsImage, ImagePlan
from .kinematics import KinematicsResult, projected_kinematics
from .profiles import AsProfile, GridProfilePlan, ProfilePlan
from .registries import DEFAULT_REGISTRY
from .result import BinNDResult, SubBinNDResult
from .science import ScienceQueries
from .volumes import AsVolumePlan, VolumePlan

if TYPE_CHECKING:
    from pynbodyext.calculate.runtime.context import ExecutionContext
    from pynbodyext.calculate.runtime.input import NodeInput


TBinNode = TypeVar("TBinNode", bound="_BinNodeBase")


def _active_keys(keys: Iterable[Any]) -> tuple[Any, ...]:
    if isinstance(keys, (str, BinQuery)):
        keys = (keys,)
    return tuple(encode_key(key) for key in keys)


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
        """Check declared geometry only. Particle-dependent conditions require a live result."""
        info = describe(key)
        spec = DEFAULT_REGISTRY.definition(key if isinstance(key, str) else key.name)
        info["available"] = spec is None or spec.matches(tuple(axis.prop for axis in self._axes))
        return info


@PostprocessorBase.dataclass
class FieldJob(PostprocessorBase[_FieldT], Generic[_FieldT]):
    """A projection with a signed, eagerly measured source."""

    signature_name = "pynbodyext.calculate.FieldJob"
    _validate_recipe_init = staticmethod(validate_query_init)
    key: Any

    def process(self, value: Any) -> _FieldT:
        return detach_field(value[decode_key(self.key)])

    @property
    def volume(self: FieldJob[Field3D]) -> VolumePlan:
        """Bind the Cartesian adapter without changing the field recipe."""
        if not isinstance(self.source, BinND) or len(self.source.axes_specs) != 3:
            raise AttributeError("volume requires a three-dimensional field.")
        return cast("VolumePlan", AsVolumePlan()(self))


class CurveJob(FieldJob[Field1D]):
    signature_name = "pynbodyext.calculate.CurveJob"

    @property
    def profile(self) -> ProfilePlan:
        return cast("ProfilePlan", AsProfile()(self))


class MapJob(FieldJob[Field2D]):
    signature_name = "pynbodyext.calculate.MapJob"

    def covering_fraction(
        self, threshold: Any, radial_edges: Any, *, mask: Any = None, pa_deg: float = 0.0, half_angle_deg: float = 90.0
    ) -> BoundPost[dict[str, SimArray]]:
        """Measure coverage on the selected column-density map in bin order."""
        return ColumnCoverage(threshold, radial_edges, mask, pa_deg, half_angle_deg)(self)

    @property
    def image(self) -> ImagePlan:
        return cast("ImagePlan", AsImage()(self))


class _BinNodeBase(CalculatorBase[BinNDResult[_FieldT], BinNDResult[_FieldT]], Generic[_FieldT]):
    __iter__ = None
    _validate_recipe_init = staticmethod(validate_query_init)

    @property
    def queries(self) -> QueryFactories:
        return QueryFactories(self._axes_for_concat())

    def select(self, *keys: str | BinQuery[Any]) -> BoundPost[SavedBins[_FieldT]]:
        """Measure these fields before restoring the frame, retaining their common geometry."""
        return select_columns(self, keys)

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
        op = Conditional(axis, field, threshold, per_dex, numerator)
        return op(self.select(*op.requires))

    def _with_queries(self, keys: Iterable[Any]) -> Self:
        active = list(self.active)
        for key in _active_keys(keys):
            if not any(same_key(key, previous) for previous in active):
                active.append(key)
        return self.with_active(active)

    @overload
    def __getitem__(self: _BinNodeBase[Field1D], key: str | BinQuery[Any]) -> CurveJob: ...
    @overload
    def __getitem__(self: _BinNodeBase[Field2D], key: str | BinQuery[Any]) -> MapJob: ...
    @overload
    def __getitem__(self, key: str | BinQuery[Any]) -> FieldJob[_FieldT]: ...
    def __getitem__(self, key: str | BinQuery[Any]) -> FieldJob[Any]:
        if not isinstance(key, (str, BinQuery)):
            raise TypeError("Select a field name or a query created by a derived factory")
        source = self._with_queries((key,))
        size = len(self._axes_for_concat())
        cls: type[FieldJob[Any]] = CurveJob if size == 1 else MapJob if size == 2 else FieldJob
        return cls(encode_key(key), source=cast("Any", source))

    kind: ClassVar[NodeKind] = BuiltinKinds.BINND
    active: tuple[Any, ...] = Param.static(default=(), kw_only=True)

    @property
    def _bin_query_version(self) -> int:
        """Preserve the address of unchanged additive measurements (ADR-054)."""
        for key in self.active:
            if isinstance(key, str) and (key == "count" or ("@" not in key and key.endswith((".sum", ".density")))):
                continue
            return 2
        return 1

    def _own_dependencies(self) -> list[CalculatorBase[Any, Any]]:
        raise NotImplementedError

    def _axes_for_concat(self) -> tuple[Bin1D, ...]:
        raise NotImplementedError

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
            return BinND((*self._axes_for_concat(), *other._axes_for_concat()), active=(*self.active, *other.active))
        return NotImplemented

    def with_active(self: TBinNode, keys: Iterable[Any]) -> TBinNode:
        """Replace the ordered queries measured in the run's coordinate frame.

        These queries are part of the calculator signature. A later, lazy query
        reads the live particles, which may already be back in their original frame.

        Parameters
        ----------
        keys : iterable of str or callable
            Query keys (e.g. ``"mass.sum"``) or callables to pre-resolve.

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
        return value

    def transform(self, transform: Any, revert: bool = True) -> Self:
        if revert:
            self.warning(
                f"{type(self).__name__} applies transform {transform} with revert=True; "
                "the subsequent binned result will be derived from the original untransformed data. "
                "Do you really want this? If so, consider setting revert=False to avoid such behavior."
            )
        return super().transform(transform, revert=revert)


@CalculatorBase.dataclass
class Bin1D(_BinNodeBase[Field1D]):
    """A single binning axis.

    Parameters
    ----------
    prop : str, callable, or CalculatorBase
        Field name (or callable / calculator) whose values are binned.
    vmin, vmax : float or str, optional
        Lower/upper bound, optionally a unit string such as ``"30 kpc"``.
    nbins : int, optional
        Number of bins.  Ignored when ``edges`` or ``lows``/``highs`` are given.
    mode : {"linear", "lin", "log", "equaln", "quantile"}, default: "linear"
        Edge-generation algorithm for the ``vmin``/``vmax``/``nbins`` path.
    edges : array-like, optional
        Explicit bin edges (overrides ``vmin``/``vmax``/``nbins``).
    lows, highs : array-like, optional
        Explicit lower/upper bounds per bin (overrides ``vmin``/``vmax``/``nbins``).
    alias : str, optional
        Short alias used by ``bins.axes.<alias>`` and dictionaries.
    include_rightmost : bool, default: True
        Whether the rightmost edge is included in the last bin.
    out_of_range : {"drop"}, default: "drop"
        How out-of-range particles are handled.
    units : str or UnitBase, optional
        Units attached to the axis values.

    Examples
    --------
    >>> import pynbody
    >>> sim = pynbody.new(dm=6)
    >>> sim["r"] = [0.5, 1.5, 2.5, 3.5, 4.5, 5.5]
    >>> sim["mass"] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    >>> bins = Bin1D("r", vmin=0, vmax=6, nbins=3)(sim)
    >>> bins["count"].tolist()
    [2, 2, 2]
    >>> bins["mass.sum"].tolist()
    [3.0, 7.0, 11.0]

    Bins can also be constructed from explicit edges or unit ranges::

    >>> bins = Bin1D("r", edges=[0, 2, 4, 6])(sim)
    >>> bins = Bin1D("r", vmin=0, vmax="30 kpc", nbins=10)(sim)
    """

    signature_name = "pynbodyext.core.calculate.Bin1D"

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
        self.active = _active_keys(self.active)
        record_init_value(self, "active", self.active)

    def _own_dependencies(self) -> list[CalculatorBase[Any, Any]]:
        return declarative_dependencies(self)

    def _axes_for_concat(self) -> tuple[Bin1D, ...]:
        return (self,)

    @property
    def profile(self) -> GridProfilePlan:
        return GridProfilePlan(self)

    def _as_binnd(self) -> BinND[Field1D]:
        return BinND((self,))

    def execute(self, ctx: ExecutionContext, input: NodeInput) -> BinNDResult:
        return self._as_binnd().execute(ctx, input)


@CalculatorBase.dataclass
class BinND(_BinNodeBase[_FieldT]):
    """An N-dimensional binned result from a product of :class:`Bin1D` axes.

    Usually created with the ``@`` operator rather than directly::

        axes = Bin1D("x", vmin=0, vmax=6, nbins=3) @ Bin1D("y", vmin=0, vmax=3, nbins=3)

    Parameters
    ----------
    axes_specs : tuple of Bin1D
        The per-axis specifications, in C order (last axis varies fastest).

    Examples
    --------
    >>> import pynbody
    >>> sim = pynbody.new(dm=6)
    >>> sim["x"] = [0, 1, 2, 3, 4, 5]
    >>> sim["y"] = [0, 0, 1, 1, 2, 2]
    >>> bins = Bin1D("x", vmin=0, vmax=6, nbins=3) @ Bin1D("y", vmin=0, vmax=3, nbins=3)
    >>> result = bins(sim)
    >>> result.shape_bins
    (3, 3)
    """

    signature_name = "pynbodyext.core.calculate.BinND"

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

    def _executor(self) -> BinExecutor:
        return BinExecutor(self)

    def execute(self, ctx: ExecutionContext, input: NodeInput) -> BinNDResult:
        return self._executor().execute(ctx, input)

    def _spawn_result(self, parent: BinNDResult, subset: Any) -> SubBinNDResult:
        return self._executor().spawn_result(parent, subset)


def Bin2D(x: Bin1D, y: Bin1D) -> BinND[Field2D]:
    """Product of two axes with the same signature as x @ y."""
    return x @ y


def Bin3D(x: Bin1D, y: Bin1D, z: Bin1D) -> BinND[Field3D]:
    """Product of three axes with the same signature as x @ y @ z."""
    return x @ y @ z
