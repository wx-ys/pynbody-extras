"""Dynamic parameter resolution for calculator-valued arguments.

This module implements runtime resolution for dynamic constructor arguments.
It allows one parameter field to accept literals, callables, calculators, and
nested containers with consistent dependency and signature behavior.

Why This Exists
---------------
Without dynamic parameter support, each calculator would need custom logic to
differentiate static inputs from runtime-dependent inputs.

With this module, calculator authors can declare dynamic fields and rely on a
shared resolver pipeline.

What Can Be Dynamic
-------------------
A dynamic value may be:

- a plain literal (for example ``10.0``)
- a callable resolved against the active simulation
- another calculator whose public value is needed first
- a nested mapping or sequence containing any of the above

Authoring Surface
-----------------
Most users do not import this module directly. Instead, they use:

- :class:`Param` fields in dataclass-style calculators
- ``dynamic_param_specs`` on manually authored classes

Runtime resolution then happens through role-base or template lifecycle hooks.

Key Helpers
-----------
The most important helpers for framework-level code are:

- :func:`dynamic_value_signature` for stable signature fragments
- :func:`dynamic_value_dependencies` for nested calculator dependency discovery
- :func:`resolve_dynamic_value` for one-value resolution in runtime/standalone
  contexts

Debugging Orientation
---------------------
This module is the first place to inspect when:

- calculator-valued constructor arguments do not resolve as expected
- dynamic values are not contributing to signatures correctly
- nested container inputs lose dependency tracking

Notes
-----
Dynamic parameter identity and dependency propagation must remain stable for
cache correctness. If dynamic signatures are unstable, repeated runs may
recompute unexpectedly.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from inspect import Parameter, signature as inspect_signature
from typing import TYPE_CHECKING, Any, Protocol, TypeVar, cast

import numpy as np
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.calculate.interfaces import CalculatorNode
from pynbodyext.util._type import get_signature_safe

if TYPE_CHECKING:
    from pynbodyext.calculate.nodes.base import CalculatorBase
    from pynbodyext.calculate.runtime.context import ExecutionContext
    from pynbodyext.calculate.runtime.input import NodeInput
    from pynbodyext.calculate.runtime.options import RunOptions

TPublic = TypeVar("TPublic")


@dataclass(frozen=True, slots=True)
class DynamicParamSpec:
    """Unit metadata for a dynamic parameter.

    Parameters
    ----------
    field_name : str, optional
        Simulation field whose units should be used when converting unit-like
        values.
    target_units : object, optional
        Explicit target units.  When omitted, ``field_name`` units are used if
        available.
    optional_units : bool, default: True
        If true, unit conversion is skipped when the field has no units.

    Notes
    -----
    An explicit target takes precedence over the units of the named simulation field.
    With optional units enabled and neither source available, the resolver leaves the
    value unchanged. Verify the physical convention for bare numerical inputs.

    Examples
    --------
    >>> from pynbodyext.calculate import DynamicParamSpec, ParamSpec
    >>> spec = ParamSpec("velocity", "dynamic", field_name="vel")
    >>> assert spec.as_dynamic_param_spec() == DynamicParamSpec(field_name="vel")
    """

    field_name: str | None = None
    target_units: Any | None = None
    optional_units: bool = True


def dynamic_value_signature(value: Any) -> Any:
    """Describe a dynamic parameter for comparison within a calculation.

    Parameters
    ----------
    value : object
        Scalar, array, calculator or nested parameter container.

    Returns
    -------
    object
        Recursive fragment incorporating calculator signatures. Arrays with
        at most 16 elements include values. Larger arrays use object identity
        and are specific to the current process.

    Notes
    -----
    The comparison sorts mapping entries by the representation of each key and treats
    lists and tuples alike. For arrays above 16 elements the identity component survives
    in-place edits. Keep those arrays fixed while relying on the signature.

    Examples
    --------
    >>> import numpy as np
    >>> from pynbodyext.calculate.params.resolution import dynamic_value_signature
    >>> dynamic_value_signature(np.array([1, 2]))
    ('array', (2,), (1, 2))
    """
    signature: Any

    if isinstance(value, CalculatorNode):
        signature = value.signature()
    elif isinstance(value, (str, bool, int, float, np.integer, np.floating)):
        signature = value.item() if isinstance(value, np.generic) else value
    elif isinstance(value, np.ndarray):
        if value.size <= 16:
            signature = ("array", tuple(value.shape), tuple(np.asarray(value).ravel().tolist()))
        else:
            signature = ("array", tuple(value.shape), str(value.dtype), id(value))
    elif isinstance(value, Mapping):
        signature = {
            "__dict__": [
                [dynamic_value_signature(key), dynamic_value_signature(item)]
                for key, item in sorted(value.items(), key=lambda pair: repr(pair[0]))
            ]
        }
    elif isinstance(value, (tuple, list)):
        signature = tuple(dynamic_value_signature(item) for item in value)
    else:
        signature = get_signature_safe(value, fallback_to_id=True)

    return signature


def dynamic_value_dependencies(value: Any) -> list[CalculatorBase[Any, Any]]:
    """Return calculator dependencies nested inside a dynamic value.

    Returns
    -------
    list
        Calculator nodes in traversal order through mapping values, tuples and
        lists. Repeated references appear once per occurrence.

    Notes
    -----
    Traversal follows mapping values and items of lists and tuples without invoking
    callables. Mapping keys are excluded. The resulting list preserves repeated
    references, so its length can exceed the number of distinct computations.

    Examples
    --------
    >>> from pynbodyext.properties import ParamSum
    >>> from pynbodyext.calculate.params.resolution import dynamic_value_dependencies
    >>> mass = ParamSum("mass")
    >>> assert dynamic_value_dependencies({"inputs": [1, mass]})[0] is mass
    """
    if isinstance(value, CalculatorNode):
        return [cast("CalculatorBase[Any, Any]", value)]
    if isinstance(value, Mapping):
        deps: list[CalculatorBase[Any, Any]] = []
        for item in value.values():
            deps.extend(dynamic_value_dependencies(item))
        return deps
    if isinstance(value, (tuple, list)):
        deps = []
        for item in value:
            deps.extend(dynamic_value_dependencies(item))
        return deps
    return []


class ValueResolver(Protocol):
    """Supply an active simulation and a public calculator value for a dynamic argument.

    See Also
    --------
    RuntimeValueResolver : Share an existing execution context.
    StandaloneValueResolver : Resolve independent values outside a graph.

    Notes
    -----
    Implement active_sim and calculator_value together so callable and
    calculator inputs refer to the same selection and coordinate frame.

    Examples
    --------
    >>> import pynbody
    >>> from pynbodyext.properties import ParamSum
    >>> sim = pynbody.new(2)
    >>> sim["mass"] = [2., 4.]
    >>> calc = ParamSum("mass")
    >>> from pynbodyext.calculate.params import ValueResolver, StandaloneValueResolver
    >>> def measure(resolver: ValueResolver):
    ...     return resolver.calculator_value(calc) / len(resolver.active_sim)
    >>> assert float(measure(StandaloneValueResolver(sim))) == 3
    """
    @property
    def active_sim(self) -> Any | None:
        """Provide the particle view available for dynamic parameter resolution, if any."""
        ...

    def calculator_value(self, node: CalculatorBase[Any, TPublic]) -> TPublic:
        """Resolve a calculator dependency to the public value used as a parameter."""
        ...


@dataclass(slots=True)
class RuntimeValueResolver:
    """Resolve dynamic inputs through a running calculator graph.

    Attributes
    ----------
    ctx : ExecutionContext
        Execution state that evaluates calculator dependencies.
    input : NodeInput
        Current selection and coordinate frame.
    edge : tuple of str or None
        Optional location of this dependency in the graph.

    Notes
    -----
    Calculator parameters are evaluated through the same context and NodeInput as the
    requesting operation. This keeps the frame, selection and eligible cache entries
    consistent. The edge records where the dependency occurs.

    Examples
    --------
    >>> import pynbody
    >>> from pynbodyext.properties import ParamSum
    >>> sim = pynbody.new(2)
    >>> sim["mass"] = [2., 4.]
    >>> calc = ParamSum("mass")
    >>> from pynbodyext.calculate import EvalEngine, ExecutionContext, NodeInput, RunOptions
    >>> from pynbodyext.calculate.params import RuntimeValueResolver
    >>> ctx = ExecutionContext(sim, ("session", id(sim)), "demo", RunOptions(), EvalEngine())
    >>> resolver = RuntimeValueResolver(ctx, NodeInput(sim, sim))
    >>> assert float(resolver.calculator_value(calc)) == 6
    """
    ctx: ExecutionContext
    input: NodeInput
    edge: tuple[str, ...] | None = None

    @property
    def active_sim(self) -> Any:
        """Return the current node input's active particle view."""
        return self.input.active_sim

    def calculator_value(self, node: CalculatorBase[Any, TPublic]) -> TPublic:
        """Resolve a calculator parameter through the current execution context and dependency edge."""
        return self.ctx.public_value(node, self.input, edge=self.edge)


@dataclass(slots=True)
class StandaloneValueResolver:
    """Evaluate dynamic arguments against a supplied snapshot outside the current graph.

    Attributes
    ----------
    sim : SimSnap or None
        Active simulation. Required for calculator or callable evaluation.
    options : RunOptions or None
        Options passed to the independent calculator evaluation.

    Notes
    -----
    A calculator argument starts an independent value request with the supplied options.
    It cannot inherit an enclosing graph's active selection. Supply the intended view
    explicitly, including any required frame changes.

    Examples
    --------
    >>> import pynbody
    >>> from pynbodyext.properties import ParamSum
    >>> sim = pynbody.new(2)
    >>> sim["mass"] = [2., 4.]
    >>> calc = ParamSum("mass")
    >>> from pynbodyext.calculate.params import StandaloneValueResolver
    >>> resolver = StandaloneValueResolver(sim)
    >>> assert float(resolver.calculator_value(calc)) == 6
    """
    sim: Any | None
    options: RunOptions | None = None

    @property
    def active_sim(self) -> Any | None:
        """Return the snapshot supplied for standalone parameter resolution, if any."""
        return self.sim

    def calculator_value(self, node: CalculatorBase[Any, TPublic]) -> TPublic:
        """Evaluate a calculator parameter on the supplied snapshot with the standalone run options."""
        if self.sim is None:
            raise ValueError("calculator-valued parameters require sim")
        return node.value(self.sim, options=self.options)


def _call_dynamic_callable(value: Any, resolver: ValueResolver) -> Any:
    sim = resolver.active_sim
    if sim is None:
        raise ValueError("callable parameters require sim")

    try:
        parameters = list(inspect_signature(value).parameters.values())
    except (TypeError, ValueError):
        return value(sim)

    required_positional = [
        parameter
        for parameter in parameters
        if parameter.kind in (Parameter.POSITIONAL_ONLY, Parameter.POSITIONAL_OR_KEYWORD)
        and parameter.default is Parameter.empty
    ]

    if len(required_positional) >= 2 and isinstance(resolver, RuntimeValueResolver):
        return value(resolver.ctx, resolver.input)

    return value(sim)


def _field_has_units(sim: Any | None, field_name: str | None) -> bool:
    if sim is None or field_name is None:
        return False
    try:
        return hasattr(sim[field_name], "units")
    except Exception:
        return False


def _convert_value_to_units(
    value: Any,
    sim: Any | None,
    *,
    field_name: str | None = None,
    target_units: Any | None = None,
    optional_units: bool = True,
    coerce_unit_string: bool = False,
) -> Any:
    if isinstance(value, str) and coerce_unit_string:
        value = units.Unit(value)

    if optional_units and target_units is None and not _field_has_units(sim, field_name):
        field_name = None

    if target_units is None:
        if field_name is None or sim is None:
            return value
        target_units = sim[field_name].units

    target_unit = units.Unit(target_units)
    context = sim.conversion_context() if sim is not None and hasattr(sim, "conversion_context") else {}

    if isinstance(value, str):
        value = units.Unit(value)
    if isinstance(value, units.UnitBase):
        return float(value.in_units(target_unit, **context))
    if isinstance(value, SimArray):
        converted = value.in_units(target_unit, **context)
        return converted.item() if converted.ndim == 0 or converted.size == 1 else converted
    if isinstance(value, np.ndarray) and (value.ndim == 0 or value.size == 1):
        return value.item()
    return value


def resolve_value_for(
    resolver: ValueResolver,
    value: Any,
    *,
    field_name: str | None = None,
    target_units: Any | None = None,
    optional_units: bool = True,
    allow_calculator: bool = True,
    allow_callable: bool = True,
    coerce_unit_string: bool = False,
) -> Any:
    """Resolve a literal, callable or calculator with a chosen simulation and unit policy.

    Parameters
    ----------
    resolver : ValueResolver
        Provider of the current simulation and dependency values.
    value : object
        Parameter to evaluate once before unit conversion.
    field_name : str, optional
        Simulation field supplying the default target units.
    target_units : unit-like, optional
        Explicit units taking precedence over the simulation field.
    optional_units : bool
        Allow absent field units when no explicit target is provided.
    allow_calculator, allow_callable : bool
        When no simulation exists, False keeps the corresponding input unevaluated.
    coerce_unit_string : bool
        Parse a string as a pynbody unit before conversion.

    Returns
    -------
    object
        Resolved value, possibly converted into the target unit system.

    See Also
    --------
    resolve_dynamic_value : Bind a running context to this operation.

    Notes
    -----
    A runtime callable with at least two required positional arguments
    receives context and input. Ordinary callables receive the simulation.
    Callable evaluation may have side effects. Use only trusted functions.

    Examples
    --------
    >>> from pynbodyext.calculate.params import StandaloneValueResolver, resolve_value_for
    >>> standalone = StandaloneValueResolver(None)
    >>> assert resolve_value_for(standalone, 4.0) == 4.0
    """
    if isinstance(value, CalculatorNode):
        if resolver.active_sim is None and not allow_calculator:
            return value
        value = resolver.calculator_value(cast("CalculatorBase[Any, Any]", value))
    elif callable(value):
        if resolver.active_sim is None and not allow_callable:
            return value
        value = _call_dynamic_callable(value, resolver)

    return _convert_value_to_units(
        value,
        resolver.active_sim,
        field_name=field_name,
        target_units=target_units,
        optional_units=optional_units,
        coerce_unit_string=coerce_unit_string,
    )


def resolve_dynamic_value(
    ctx: ExecutionContext,
    input: NodeInput,
    value: Any,
    *,
    field_name: str | None = None,
    target_units: Any | None = None,
    optional_units: bool = True,
) -> Any:
    """Evaluate one dynamic parameter in the active calculation frame and convert its units.

    Parameters
    ----------
    ctx : ExecutionContext
        Current runtime, including shared dependency results.
    input : NodeInput
        View used to evaluate dynamic arguments.
    value : object
        Literal, calculator or callable to resolve.
    field_name : str, optional
        Simulation field supplying the default target units.
    target_units : unit-like, optional
        Explicit units taking precedence over the simulation field.
    optional_units : bool
        Allow absent field units when no explicit target is provided.

    Returns
    -------
    object
        Public value after optional conversion.

    See Also
    --------
    resolve_value_for : Use the same conversion outside the running graph.

    Notes
    -----
    Resolve a calculator to its public value or invoke the callable in the active frame
    before converting units. A unit-bearing scalar converts to the requested units using
    the snapshot context. A bare number carries no unit information for the resolver to
    convert.

    Examples
    --------
    With an active execution context ctx and its NodeInput named node_input,

    >>> from pynbodyext.calculate import resolve_dynamic_value
    >>> value = resolve_dynamic_value(ctx, node_input, 5.0)
    >>> assert value == 5.0
    """
    return resolve_value_for(
        RuntimeValueResolver(ctx, input),
        value,
        field_name=field_name,
        target_units=target_units,
        optional_units=optional_units,
    )
