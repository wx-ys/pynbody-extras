"""Symbolic property expression nodes.

The framework represents arithmetic on properties as calculator nodes instead
of evaluating eagerly.  This allows expressions such as ``2 * ParamContain(...)``
to become dependencies that are resolved inside the same run context as the
calculator that consumes them.

Examples
--------
Build a symbolic aperture radius::

    re = ParamContain("r", frac=0.5, parameter="mass")
    aperture = Sphere(2 * re)
"""

from __future__ import annotations

import operator
from typing import TYPE_CHECKING, Any, Generic, TypeAlias, TypeVar

import numpy as np
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.calculate.result.enums import BuiltinKinds
from pynbodyext.util.arrays import scaled_values

from .base import CalculatorBase
from .properties import PropertyBase

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from pynbodyext.calculate.runtime.context import ExecutionContext
    from pynbodyext.calculate.runtime.input import NodeInput

TValue = TypeVar("TValue")

Addable: TypeAlias = SimArray | float | np.ndarray | int | bool | PropertyBase[Any] | None


def _clip_bound(bound: Any, value: Any) -> Any:
    if not (units.has_unit(bound) or units.is_unit(bound)):
        return bound
    if not units.has_unit(value):
        raise ValueError("A unit-bearing clip bound requires a unit-bearing value.")
    context = value.conversion_context()
    if units.is_unit(bound):
        return bound.in_units(value.units, **context)
    return scaled_values(np.asarray(bound), bound.units.ratio(value.units, **context))


def as_property(other: object | None) -> PropertyBase[Any]:
    """Coerce a value or calculator into a property expression node."""
    if isinstance(other, PropertyBase):
        return other
    # only PropertyBase supports operations,
    # so we wrap calculators in a PropertyBase bridge to allow them to be used in expressions.
    if isinstance(other, CalculatorBase):
        return CalculatorValueProperty(other)
    return ConstantProperty(other)


def make_binary_op(op_name: str, left: PropertyBase[Any], right: PropertyBase[Any]) -> PropertyBase[Any]:
    """Create a binary operation property."""
    return OpProperty(op_name, [left, right])


def make_unary_op(op_name: str, operand: PropertyBase[Any]) -> PropertyBase[Any]:
    """Create a unary operation property."""
    return OpProperty(op_name, [operand])


def make_clip_op(
    value: PropertyBase[Any], *, vmin: object | None = None, vmax: object | None = None
) -> PropertyBase[Any]:
    """Create a symbolic ``numpy.clip`` property expression."""
    return OpProperty("clip", [value, as_property(vmin), as_property(vmax)])


def make_associative_op(op_name: str, left: PropertyBase[Any], right: PropertyBase[Any]) -> PropertyBase[Any]:
    """Flatten only the left spine, preserving grouping, scope and source order."""
    if (
        type(left) is ConstantProperty
        and type(right) is ConstantProperty
        and left.scope.is_empty
        and right.scope.is_empty
    ):
        numeric = (int, float, np.integer, np.floating, np.ndarray)
        if isinstance(left._value, numeric) and isinstance(right._value, numeric):
            func = operator.add if op_name == "add" else operator.mul
            return ConstantProperty(func(left._value, right._value))

    if type(left) is OpProperty and left.op_name == op_name and left.scope.is_empty:
        return OpProperty(op_name, [*left.operands, right])
    return make_binary_op(op_name, left, right)


class ConstantProperty(PropertyBase[TValue]):
    """Property expression that always returns a constant value.

    Parameters
    ----------
    value : object
        Literal supplied unchanged for every input.
    name : str, optional
        Display label for the node.

    Returns
    -------
    object
        The stored literal. Treat shared arrays as read-only once signed.

    See Also
    --------
    OpProperty : Combine a literal with a measured operand.

    Notes
    -----
    Evaluation ignores the current selection and frame. The stored object participates in
    the recipe signature and is returned directly. Build a new expression after
    changing an array. A stale signed literal is rejected before result reuse.

    Examples
    --------
    >>> import pynbody
    >>> sim = pynbody.new(star=2)
    >>> from pynbodyext.calculate.nodes.expr import ConstantProperty
    >>> assert ConstantProperty(4)(sim) == 4
    """

    node_kind = BuiltinKinds.PROPERTY

    def __init__(self, value: TValue, *, name: str | None = None) -> None:
        super().__init__(name=name)
        self._value = value

    @property
    def tree_label(self) -> str:
        """Display the constant's representation in the dependency tree."""
        return f"Const({self._value!r})"

    def signature_payload(self) -> Mapping[str, Any] | None:
        """Include the constant value in the calculator signature."""
        return {"value": self._value}

    def calculate(self, sim: Any, params: Any = None) -> TValue:
        """Return the stored constant independently of the simulation."""
        return self._value

    def _repr_fields(self) -> list[tuple[str | None, Any]]:
        fields: list[tuple[str | None, Any]] = [("value", self._value)]
        if self.name is not None:
            fields.append(("name", self.name))
        return fields

    def __repr__(self) -> str:
        return f"ConstantProperty(value={self._value!r})"


class LambdaProperty(PropertyBase[TValue]):
    """Property expression backed by a callable ``func(sim)``.

    Parameters
    ----------
    func : callable
        Function accepting a snapshot or selected view.
    name : str, optional
        Label used when displaying the calculation.

    Returns
    -------
    object
        Value returned by func on the current input.

    See Also
    --------
    PropertyBase : Define a named calculator for repeatable recipes.

    Notes
    -----
    A local function may have no portable reconstruction path. Check the
    signature before saving a reusable recipe.

    Examples
    --------
    >>> import pynbody
    >>> sim = pynbody.new(star=2)
    >>> from pynbodyext.calculate.nodes.expr import LambdaProperty
    >>> assert LambdaProperty(len)(sim) == 2
    """

    signature_name = "pynbodyext.calculate.LambdaProperty"

    node_kind = BuiltinKinds.PROPERTY

    def __init__(self, func: Callable[[Any], TValue], *, name: str | None = None) -> None:
        super().__init__(name=name)
        self._func = func

    def signature_payload(self) -> Mapping[str, Any] | None:
        """Identify the expression's callable in the signature payload."""
        return {"func": self._func}

    def calculate(self, sim: Any, params: Any = None) -> TValue:
        """Apply the stored callable to the current simulation."""
        return self._func(sim)

    def _repr_fields(self) -> list[tuple[str | None, Any]]:
        fields: list[tuple[str | None, Any]] = [("func", self._func)]
        if self.name is not None:
            fields.append(("name", self.name))
        return fields

    def __repr__(self) -> str:
        return f"LambdaProperty(func={self._func!r})"


class CalculatorValueProperty(PropertyBase[TValue], Generic[TValue]):
    """Bridge that exposes any calculator as a property expression."""

    node_kind = BuiltinKinds.PROPERTY

    def __init__(self, calculator: CalculatorBase[Any, TValue], *, name: str | None = None) -> None:
        super().__init__(name=name)
        self.calculator = calculator

    def declared_dependencies(self) -> list[CalculatorBase[Any, Any]]:
        """Declare the wrapped calculator as the sole dependency."""
        return [self.calculator]

    def _repr_fields(self) -> list[tuple[str | None, Any]]:
        fields: list[tuple[str | None, Any]] = [("calculator", self.calculator)]
        if self.name is not None:
            fields.append(("name", self.name))
        return fields

    @property
    def tree_label(self) -> str:
        """Show the wrapped calculator's label in the dependency tree."""
        return self.calculator.tree_label

    def children(self) -> list[CalculatorBase[Any, Any]]:
        """Delegate the dependency tree children to the wrapped calculator."""
        return self.calculator.children()

    def calculate(self, sim: Any, params: Any = None) -> Any:
        """Reject direct calculation because the wrapped calculator needs the execution engine."""
        raise RuntimeError("CalculatorValueProperty must execute through the engine.")

    def execute(self, ctx: ExecutionContext, input: NodeInput) -> Any:
        """Read the wrapped calculator's public value on the current input."""
        with ctx.phase(self, "calculate"):
            return ctx.public_value(self.calculator, input)


_OP_TREE_SYMBOLS = {
    "add": "+",
    "mul": "*",
    "sub": "-",
    "truediv": "/",
    "pow": "**",
    "lt": "<",
    "le": "<=",
    "gt": ">",
    "ge": ">=",
    "eq": "==",
    "ne": "!=",
    "neg": "-",
    "pos": "+",
    "abs": "abs",
    "clip": "clip",
}


class OpProperty(PropertyBase[Any]):
    """Symbolic property operation evaluated by the execution engine.

    Parameters
    ----------
    op_name : str
        Operation identifier used by the expression engine.
    operands : list of PropertyBase
        Ordered input nodes.
    name : str, optional
        Label for the composed result.

    Returns
    -------
    object
        Computed value with units and broadcasting determined by the operator.

    See Also
    --------
    ConstantProperty : Supply a scalar scale factor.

    Notes
    -----
    Use arithmetic on property nodes to build the graph. Evaluate the
    expression through the engine so each dependency is resolved in scope.

    Examples
    --------
    >>> import pynbody
    >>> sim = pynbody.new(star=2)
    >>> from pynbodyext.calculate.nodes.expr import LambdaProperty
    >>> count = LambdaProperty(len)
    >>> assert (2 * count + 1)(sim) == 5
    """

    node_kind = BuiltinKinds.OP

    def __init__(self, op_name: str, operands: list[PropertyBase[Any]], *, name: str | None = None) -> None:
        super().__init__(name=name)
        self.op_name = op_name
        self.operands = operands

    @property
    def tree_label(self) -> str:
        """Label the operation with its display symbol or its registered name."""
        symbol = _OP_TREE_SYMBOLS.get(self.op_name, self.op_name)
        return f"OpProperty({symbol})"

    def signature_payload(self) -> Mapping[str, Any] | None:
        """Record the operation name separately from the operand dependencies."""
        return {"op_name": self.op_name}

    def declared_dependencies(self) -> list[CalculatorBase[Any, Any]]:
        """List the operation's operand calculators in evaluation order."""
        return list(self.operands)

    def _repr_group(self) -> tuple[str, int]:
        return "operands", len(self.operands)

    def _repr_graph_rows(self) -> list[tuple[str, Any]]:
        return [("op", self.op_name), *super()._repr_graph_rows()]

    def _repr_fields(self) -> list[tuple[str | None, Any]]:
        fields: list[tuple[str | None, Any]] = [("op", self.op_name), ("operands", len(self.operands))]
        if self.name is not None:
            fields.append(("name", self.name))
        return fields

    def calculate(self, sim: Any, params: Any = None) -> Any:
        """Reject direct calculation because the engine must evaluate the operands."""
        raise RuntimeError("OpProperty must execute through the engine.")

    def execute(self, ctx: ExecutionContext, input: NodeInput) -> Any:
        """Apply arithmetic, comparison or clipping to the operands' public values."""
        func_map: dict[str, Callable[[Any, Any], Any]] = {
            "add": operator.add,
            "mul": operator.mul,
            "sub": operator.sub,
            "truediv": operator.truediv,
            "pow": operator.pow,
            "lt": operator.lt,
            "le": operator.le,
            "gt": operator.gt,
            "ge": operator.ge,
            "eq": operator.eq,
            "ne": operator.ne,
        }
        unary_map: dict[str, Callable[[Any], Any]] = {"neg": operator.neg, "pos": lambda x: +x, "abs": operator.abs}

        with ctx.phase(self, "calculate"):
            if self.op_name in unary_map:
                value = ctx.public_value(self.operands[0], input)
                return unary_map[self.op_name](value)

            if self.op_name == "clip":
                value = ctx.public_value(self.operands[0], input)
                vmin = _clip_bound(ctx.public_value(self.operands[1], input), value)
                vmax = _clip_bound(ctx.public_value(self.operands[2], input), value)
                if isinstance(value, SimArray):
                    return SimArray(np.clip(np.asarray(value), vmin, vmax), value.units, sim=value.sim)
                return np.clip(value, vmin, vmax)

            if self.op_name in ("add", "mul"):
                op_func = func_map[self.op_name]
                values = [ctx.public_value(operand, input) for operand in self.operands]
                acc = values[0]
                for value in values[1:]:
                    acc = op_func(acc, value)
                return acc

            if self.op_name in func_map:
                left = ctx.public_value(self.operands[0], input)
                right = ctx.public_value(self.operands[1], input)
                return func_map[self.op_name](left, right)

        raise ValueError(f"Unknown op_name {self.op_name!r}")

    def __repr__(self) -> str:
        return f"OpProperty(op={self.op_name!r}, operands={len(self.operands)})"
