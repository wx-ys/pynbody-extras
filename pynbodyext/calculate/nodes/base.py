"""Base abstractions for executable calculator nodes.

This module defines :class:`CalculatorBase`, the lowest-level public base class
in the calculator framework, together with helper types used for scoped
calculators and grouped execution.

Most user-defined calculators should not inherit from :class:`CalculatorBase`
directly.

Choosing A Base Class
---------------------
Choose the narrowest base class that matches the node.

1. Use :class:`PropertyBase` for a read-only derived value.
2. Use :class:`FilterBase` for a boolean mask.
3. Use :class:`TransformBase` for a temporary mutation.
4. If none of those fit, but the node still follows the standard runtime
   lifecycle, subclass :class:`RuntimeCalculatorBase`.
5. Only subclass :class:`CalculatorBase` directly when you need to implement
   :meth:`execute` yourself.

Why CalculatorBase Is The Last Resort
-------------------------------------
Direct subclasses of :class:`CalculatorBase` own their execution model. That
usually means the node needs custom orchestration rather than the standard
property, filter, transform, or runtime-template workflow.

Typical reasons to inherit from :class:`CalculatorBase` directly are:

- evaluating child calculators in a custom order
- exposing a richer raw payload and a different public value
- handling failures or branching in a custom way
- acting like a small workflow rather than a single calculation

Direct Subclass Example
-----------------------
A direct subclass usually implements :meth:`signature_payload`,
:meth:`declared_dependencies`, and :meth:`execute`::

    class HotMassFraction(CalculatorBase[dict[str, float], float]):
        def __init__(self, hot_mass, total_mass):
            super().__init__()
            self.hot_mass = hot_mass
            self.total_mass = total_mass

        def signature_payload(self):
            return {"hot_mass": self.hot_mass, "total_mass": self.total_mass}

        def declared_dependencies(self):
            return [self.hot_mass, self.total_mass]

        def execute(self, ctx, input):
            hot = ctx.public_value(self.hot_mass, input)
            total = ctx.public_value(self.total_mass, input)
            if total == 0:
                raise ValueError("total mass is zero")
            return {"hot_mass": float(hot), "total_mass": float(total), "fraction": float(hot / total)}

        def public_value(self, value):
            return value["fraction"]


    result = HotMassFraction(ParamSum("mass").filter(TemperatureAbove(1.0e5)), ParamSum("mass")).run(sim)

    print(result.value)

Raw Value Versus Public Value
-----------------------------
A calculator node may keep a raw runtime payload that is richer than the public
value exposed at the root of the result. Override :meth:`public_value` when the
root output should be a projection of that raw payload.

This pattern is useful when the node needs to preserve extra diagnostics or
intermediate statistics while still behaving like a scalar-valued calculator.

Composition
-----------
A direct :class:`CalculatorBase` subclass still composes with filters,
transforms, naming, and pipelines like any other calculator.

Notes
-----
Keep :meth:`signature_payload` stable across structurally equivalent
instances. If the node depends on child calculators, always expose them through
:meth:`declared_dependencies` so traversal, caching, and result graphs stay
correct.

Most subclasses should not override :meth:`run` or :meth:`__call__`.
"""

from __future__ import annotations

import warnings
from abc import ABC
from collections.abc import Mapping  # noqa: TC003 - inherited class annotations
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Generic,
    TypeVar,
    cast,
    overload,
)

from pynbodyext.calculate.interfaces import _register_builtin_calculator_base, register_signature_type
from pynbodyext.calculate.nodes.mixins import (
    _CalculatorComposeMixin,
    _CalculatorDisplayMixin,
    _CalculatorGraphMixin,
    _CalculatorLoggingMixin,
    _CalculatorRunMixin,
    _CalculatorSignatureMixin,
)
from pynbodyext.calculate.params import DynamicParamSpec  # noqa: TC001 - inherited class annotations
from pynbodyext.calculate.params.fields import Param
from pynbodyext.calculate.result.enums import (
    BuiltinKinds,
    CachePolicy,
    EffectPolicy,
    NodeKind,
    RecordPolicy,
    normalize_kind,
)
from pynbodyext.calculate.runtime.options import RunOptions
from pynbodyext.calculate.runtime.scopes import ScopeSpec
from pynbodyext.util._type import TypeVarTuple, Unpack, dataclass_transform

if TYPE_CHECKING:
    from collections.abc import Callable

    from pynbodyext.calculate.runtime.context import ExecutionContext
    from pynbodyext.calculate.runtime.engine import EvalEngine
    from pynbodyext.calculate.runtime.input import NodeInput

T = TypeVar("T")
U = TypeVar("U")
Ts = TypeVarTuple("Ts")
Us = TypeVarTuple("Us")
TCalc = TypeVar("TCalc", bound="CalculatorBase[Any, Any]")

TRaw = TypeVar("TRaw")
TPublic = TypeVar("TPublic")


@dataclass_transform(field_specifiers=(Param, Param.static))
class CalculatorBase(
    _CalculatorSignatureMixin,
    _CalculatorGraphMixin,
    _CalculatorLoggingMixin,
    _CalculatorDisplayMixin,
    _CalculatorRunMixin[TRaw, TPublic],
    _CalculatorComposeMixin[TRaw, TPublic],
    Generic[TRaw, TPublic],
    ABC,
):
    """Abstract base class for executable calculator nodes.

    Parameters
    ----------
    name : str, optional
        Human-readable node name.  Named nodes are registered in
        :attr:`Result.named` and can be retrieved with :meth:`Result.get` when
        their value is available.
    record_policy : RecordPolicy, optional
        Controls whether raw and public values are retained in the returned
        :class:`Result`.
    default_options : RunOptions, optional
        Default execution options used by :meth:`run`, :meth:`__call__`, and
        :meth:`value`.

    Notes
    -----
    Subclasses should make :meth:`signature_payload` stable for calculators
    that should share cache entries across equivalent instances.

    Examples
    --------
    >>> import pynbody
    >>> from pynbodyext.properties import ParamSum
    >>> sim = pynbody.new(2)
    >>> sim["mass"] = [2., 4.]
    >>> calc = ParamSum("mass")
    >>> from pynbodyext.calculate import CalculatorBase
    >>> replay = CalculatorBase.from_key(calc.signature_key)
    >>> assert float(replay(sim)) == 6
    """

    node_kind: NodeKind = BuiltinKinds.CALCULATOR
    effect: EffectPolicy = EffectPolicy.CONTEXTUAL
    cacheable: bool = True
    parallel_safe: bool = True
    _manages_output_scopes = False
    cache_policy: CachePolicy = CachePolicy.AUTO

    def _can_inline(self) -> bool:
        """Flatten only an intermediate with no separate execution request."""
        return (
            self.scope.is_empty and self.name is None and self.record_policy is None
            and self.cache_policy == CachePolicy.AUTO and self.cacheable and self.effect != EffectPolicy.MUTATING
        )

    # Mapping of dynamic parameter names to unit metadata used for runtime resolution.
    # See :meth:`resolve_dynamic_param` and :mod:`.params` for details.
    dynamic_param_specs: ClassVar[Mapping[str, DynamicParamSpec | str | None]] = {}

    #: Whether :meth:`check_input` should warn about a particle set with no
    #: particles.  Set False on a node that answers an empty input as a matter of
    #: design — a transform that is deliberately a no-op, say — where the warning
    #: would be noise about a supported state.
    warns_on_empty_input: ClassVar[bool] = True

    #: The stable name this class has in signature payloads — conventionally its
    #: public import path (``"pynbodyext.filters.Sphere"``), so moving the defining
    #: module does not change any stored key.  ``None`` means the class path.
    #: Read from the class itself only: a subclass is a different calculator.
    signature_name: ClassVar[str | None] = None
    #: Bump when what the calculator computes changes for the same parameters;
    #: the version is part of the signature, so stored results stop matching.
    #: Read from the class itself only, like :attr:`signature_name`.
    signature_version: ClassVar[int] = 0

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        register_signature_type(cls)

    @overload
    @classmethod
    def dataclass(cls, target: type[TCalc], **dataclass_kwargs: Any) -> type[TCalc]: ...

    @overload
    @classmethod
    def dataclass(cls, target: None = None, **dataclass_kwargs: Any) -> Callable[[type[TCalc]], type[TCalc]]: ...

    @classmethod
    @dataclass_transform(field_specifiers=(Param, Param.static))
    def dataclass(
        cls, target: type[TCalc] | None = None, **dataclass_kwargs: Any
    ) -> type[TCalc] | Callable[[type[TCalc]], type[TCalc]]:
        """Decorate an explicit subclass with dataclass-style calculator fields."""
        from pynbodyext.calculate.nodes.declarative import dataclass_calc

        def wrap(raw_cls: type[TCalc]) -> type[TCalc]:
            if not issubclass(raw_cls, cls):
                raise TypeError(f"{cls.__name__}.dataclass can only decorate {cls.__name__} subclasses.")
            decorator: Any = dataclass_calc
            return decorator(raw_cls, **dataclass_kwargs)

        if target is None:
            return wrap
        return wrap(target)

    def _init_dataclass_base(self) -> None:
        CalculatorBase.__init__(
            self,
            name=getattr(self, "name", None),
            record_policy=getattr(self, "record_policy", None),
            default_options=getattr(self, "default_options", None),
        )

    def __init__(
        self,
        *,
        name: str | None = None,
        record_policy: RecordPolicy | None = None,
        default_options: RunOptions | None = None,
    ) -> None:
        self.name = name
        self.record_policy = record_policy
        self.default_options = default_options or RunOptions()
        self.scope = ScopeSpec()

    @property
    def kind(self) -> NodeKind:
        """Normalized node kind used for display and signatures."""
        return normalize_kind(getattr(self, "node_kind", BuiltinKinds.CALCULATOR))

    def check_input(self, sim: Any) -> None:
        """Look over the particle set this node is about to be computed from.

        Called by the executor just before :meth:`execute`, so *every* node gets
        the same look at its input without writing anything itself — including the
        ones that implement their own ``execute`` and never go through
        :class:`RuntimeCalculatorBase` (``Pipeline``, ``CombinedCalculator``, the
        bin nodes).

        The default warns when there are no particles at all.  An empty set is a
        legitimate state to be *in* — a filter that matched nothing is the usual
        way to reach it — and a calculator is entitled to answer it (a sum over
        nothing is zero).  But most cannot, and what follows is NumPy's report
        (``index -1 is out of bounds for axis 0 with size 0``), which names
        neither the calculator nor the reason.  This does, so the two can be read
        together.

        A calculator that cannot answer an empty set *at all* should say so itself
        — either by overriding this and raising, or in its own ``compute`` — since
        that is a fact about the calculation rather than about the input.

        Parameters
        ----------
        sim : pynbody.snapshot.SimSnap
            The snapshot view this node was given, already narrowed by any scope.
        """
        if self.warns_on_empty_input and len(sim) == 0:
            warnings.warn(
                f"{type(self).__name__} received a snapshot with no particles; anything computed from "
                "them is empty.  If a filter selected them, that filter matched nothing.",
                UserWarning,
                stacklevel=3,
            )

    def execute(self, ctx: ExecutionContext, input: NodeInput) -> TRaw:
        """Execute the calculator against an active :class:`NodeInput`.

        Parameters
        ----------
        ctx : ExecutionContext
            Runtime context that owns cache, trace, perf, and dependency
            evaluation state.
        input : NodeInput
            Snapshot view and active scope for this evaluation.

        Returns
        -------
        TRaw
            Raw calculator value before public-value conversion.
        """
        raise NotImplementedError

    def _requires_frame(self) -> bool:
        """Whether consuming this node as a dependency requires an undo scope."""
        return False

    def _owns_transform_inputs(self) -> bool:
        """A measurement owns bare transform dependencies until its value is materialized."""
        if self.kind == BuiltinKinds.TRANSFORM:
            return False
        return any(child._requires_frame() for child in self.declared_dependencies()) or any(
            child._requires_frame() for child in self.dynamic_param_dependencies()
        )

    def _execute_in_scope(self, ctx: ExecutionContext, input: NodeInput) -> TRaw:
        return self.execute(ctx, input)

    def materialize(self, ctx: ExecutionContext, value: TRaw) -> TRaw:
        """Return the raw calculator result unchanged unless a subclass needs to materialize it."""
        return value

    def public_value(self, value: TRaw) -> TPublic:
        """Expose the raw value as the public value by default."""
        return cast("TPublic", value)

    def materialize_public(self, ctx: ExecutionContext, value: TPublic) -> TPublic:
        """Pass an already public value through without further materialization."""
        return value


class _BatchCaller(Generic[TPublic]):
    """Lightweight callable returned by :meth:`CalculatorBase.batch`.

    Holds a pre-computed node signature and a single
    :class:`~pynbodyext.calculate.runtime.engine.EvalEngine` so that
    repeated calls to :meth:`__call__` pay only the unavoidable per-sim
    cost (``ExecutionContext`` creation + actual ``execute()`` work).
    """

    __slots__ = ("_node", "_engine", "_options", "_node_sig")

    def __init__(
        self,
        node: CalculatorBase[Any, TPublic],
        engine: EvalEngine,
        options: RunOptions,
        node_sig: tuple[Any, ...],
    ) -> None:
        self._node = node
        self._engine = engine
        self._options = options
        self._node_sig = node_sig

    def __call__(self, sim: Any) -> TPublic:
        """Evaluate the node on *sim* using the lightweight engine path."""
        return self._engine.run_light(
            self._node,
            sim,
            self._options,
            _precomputed_node_sig=self._node_sig,
        )


class CombinedCalculator(CalculatorBase[tuple[Unpack[Ts]], tuple[Unpack[Ts]]], Generic[Unpack[Ts]]):
    """Calculator that evaluates several calculators and returns a tuple.

    Parameters
    ----------
    *items : CalculatorBase
        Calculators evaluated on the same selected input.
    name : str, optional
        Display label for the combined calculation.

    Returns
    -------
    tuple
        Public child values in operand order, preserving their units.

    See Also
    --------
    Pipeline : Collect named outputs with shared dependencies.

    Notes
    -----
    Each child receives the same input view. Nested combinations flatten into one tuple
    of public values in operand order, retaining each value's units. The operator & here
    groups calculator outputs. On two filters it instead intersects masks.

    Examples
    --------
    Combine two totals in the same particle selection with the ``&`` operator.

    >>> import pynbody
    >>> from pynbodyext.properties import ParamSum
    >>> sim = pynbody.new(2)
    >>> sim["mass"] = [2., 4.]
    >>> sim["x"][:] = [1., 3.]
    >>> calc = ParamSum("mass") & ParamSum("x")
    >>> mass, x_sum = calc.value(sim)
    >>> assert float(mass) == 6 and float(x_sum) == 4
    """

    node_kind = BuiltinKinds.COMBINED
    items: tuple[CalculatorBase[Any, Any], ...]

    def __init__(self, *items: CalculatorBase[Any, Any], name: str | None = None) -> None:
        super().__init__(name=name)
        flat: list[CalculatorBase[Any, Any]] = []
        for item in items:
            if type(item) is CombinedCalculator and item._can_inline():
                flat.extend(item.items)
            else:
                flat.append(item)
        self.items = tuple(flat)

    @overload  # type: ignore[override]
    def __and__(self, other: CalculatorBase[Any, U]) -> CombinedCalculator[Unpack[Ts], U]: ...

    @overload
    def __and__(self, other: CombinedCalculator[Any]) -> CombinedCalculator[Any]: ...

    def __and__(self, other: object) -> CombinedCalculator[Any]:
        if not isinstance(other, CalculatorBase):
            raise TypeError(f"unsupported operand for &: {type(other)!r}")
        return CombinedCalculator(self, other)

    def declared_dependencies(self) -> list[CalculatorBase[Any, Any]]:
        """List the combined calculators in the order of their tuple outputs."""
        return list(self.items)

    def _repr_group(self) -> tuple[str, int]:
        return "items", len(self.items)

    def _repr_fields(self) -> list[tuple[str | None, Any]]:
        fields: list[tuple[str | None, Any]] = [("items", len(self.items))]
        if self.name is not None:
            fields.append(("name", self.name))
        return fields

    def execute(self, ctx: ExecutionContext, input: NodeInput) -> tuple[Unpack[Ts]]:
        """Evaluate each child on the same input and return its public value in an ordered tuple."""
        with ctx.phase(self, "calculate"):
            values = []
            for item in self.items:
                value = ctx.public_value(item, input)
                if isinstance(item, CombinedCalculator):
                    values.extend(value)
                else:
                    values.append(value)
            return tuple(values)


_register_builtin_calculator_base(CalculatorBase)
