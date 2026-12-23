"""Runtime helper objects for calculator subclass extension hooks."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Generator

    from pynbodyext.calculate.nodes.base import CalculatorBase

    from .context import ExecutionContext
    from .input import NodeInput


_CURRENT_RUNTIME: ContextVar[Any] = ContextVar("pynbodyext_calculate_current_runtime", default=None)


def current_runtime() -> CalcRuntime | None:
    """Return the calculator runtime currently executing on this context.

    Returns
    -------
    CalcRuntime or None
        Binding for the current execution context, or None outside a hook.

    See Also
    --------
    bind_runtime : Temporarily expose a runtime to nested operations.

    Notes
    -----
    A hook sees the innermost runtime bound in its execution context. Check for None
    before using runtime services in a helper that can also be called outside the
    evaluation engine.

    Examples
    --------
    Standalone inspection outside a calculation.

    >>> from pynbodyext.calculate.runtime.runtime import current_runtime
    >>> assert current_runtime() is None
    """
    return _CURRENT_RUNTIME.get()


@contextmanager
def bind_runtime(runtime: CalcRuntime) -> Generator[None]:
    """Temporarily expose ``runtime`` to simple subclass hooks.

    Parameters
    ----------
    runtime : CalcRuntime
        Context-local facade to expose inside the block.

    Returns
    -------
    context manager
        Restores the previous binding on exit, including exceptional exits.

    See Also
    --------
    current_runtime : Inspect the binding without replacing it.

    Notes
    -----
    The binding is local to the active execution context. Nested blocks temporarily
    shadow the outer runtime and restore it on exit, even after an exception. This lets a
    hook access its current run without a process-wide singleton.

    Examples
    --------
    An adapter inside an evaluation hook can rebind its caller's runtime temporarily.

    >>> from pynbodyext.calculate.runtime import bind_runtime, current_runtime
    >>> outer = current_runtime()
    >>> with bind_runtime(outer):
    ...     assert current_runtime() is outer and outer is not None
    >>> assert current_runtime() is outer
    """
    token = _CURRENT_RUNTIME.set(runtime)
    try:
        yield
    finally:
        _CURRENT_RUNTIME.reset(token)


@dataclass(slots=True)
class CalcRuntime:
    """Small runtime facade passed to advanced calculator hooks.

    Attributes
    ----------
    ctx : ExecutionContext
        Current execution context and graph state.
    input : NodeInput
        Input determining the active simulation view.
    node : CalculatorBase[Any, Any]
        Calculator whose hook is executing.

    Notes
    -----
    Use evaluate(child) to keep the dependency in the current graph. The
    runtime is valid only during its evaluation hooks.

    Examples
    --------
    Inside a property calculation, use the same input for a mass dependency.

    >>> from pynbodyext.calculate.runtime import current_runtime
    >>> from pynbodyext.properties import ParamSum
    >>> rt = current_runtime()
    >>> assert rt.public_value(ParamSum("mass")) == rt.sim["mass"].sum()
    """

    ctx: ExecutionContext
    input: NodeInput
    node: CalculatorBase[Any, Any]

    @property
    def sim(self) -> Any:
        """Return the active particle view for this calculator hook."""
        return self.input.active_sim

    def evaluate(self, child: CalculatorBase[Any, Any]) -> Any:
        """Evaluate a child on the current input and return its execution record."""
        return self.ctx.evaluate(child, self.input)

    def public_value(self, child: CalculatorBase[Any, Any]) -> Any:
        """Evaluate a child on this input and return its public value."""
        return self.ctx.public_value(child, self.input)

    def raw_value(self, child: CalculatorBase[Any, Any]) -> Any:
        """Retrieve a child's raw runtime value on the current input."""
        return self.ctx.raw_value(child, self.input)

    def phase(self, name: str) -> Any:
        """Open a named execution phase for this calculator node."""
        return self.ctx.phase(self.node, name)

    def log(self, level: str, message: str, *, phase: str | None = None) -> None:
        """Log a message against the current node and optional phase."""
        current = self.ctx.current_node
        self.ctx.log(level, message, node_id=current.node_id if current is not None else None, phase=phase)


@dataclass(slots=True)
class TransformRuntime(CalcRuntime):
    """Runtime facade for transform hooks.

    Attributes
    ----------
    measure_input : NodeInput
        Input used to determine transformation parameters.
    measure_sim : Any
        Simulation on which the parameters were measured.
    target : Any
        View or ancestor that receives the change.

    Notes
    -----
    The measurement view can be smaller than the transformed target when
    an operation moves the whole snapshot.

    Examples
    --------
    Translate a working snapshot sim and restore it after measuring in the new frame.

    >>> import numpy as np
    >>> from pynbodyext.transforms import ShiftPosTo
    >>> x = sim["x"].copy()
    >>> handle = ShiftPosTo(np.array([1.0, 0.0, 0.0]))(sim)
    >>> try:
    ...     assert np.allclose(sim["x"], x - 1)
    ... finally:
    ...     handle.revert()
    """

    measure_input: NodeInput
    measure_sim: Any
    target: Any
