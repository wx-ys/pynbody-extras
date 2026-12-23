"""Framework-specific exceptions for calculator execution."""

from __future__ import annotations


class CalculatorError(RuntimeError):
    """Base class for calculator framework runtime errors.

    See Also
    --------
    CycleError : Dependency graph failure.

    Notes
    -----
    Catch this base exception at a calculator boundary. When errors are
    collected, inspect the failed node and its dependencies for context.

    Examples
    --------
    Handle a framework failure at a graph inspection boundary while preserving
    the specific exception type.

    >>> from pynbodyext.calculate.result.exceptions import CalculatorError
    >>> from pynbodyext.calculate.result.result import Result, ResultNode
    >>> from pynbodyext.calculate.result.query import ResultQuery
    >>> root = ResultNode("root", kind="property", signature=())
    >>> root.children.append("root")
    >>> graph = Result(None, root=root, nodes={"root": root})
    >>> from pynbodyext.calculate.result.exceptions import CycleError
    >>> try:
    ...     ResultQuery.walk_depth_first(graph)
    ... except CalculatorError as exc:
    ...     failure = exc
    >>> assert isinstance(failure, CycleError)
    """


class CycleError(CalculatorError):
    """Raised when calculator evaluation encounters a dependency cycle.

    See Also
    --------
    dynamic_value_dependencies : Inspect nested calculator parameters.

    Notes
    -----
    Check dynamic parameters as well as explicit children for a dependency
    back to the same calculation. Break the cycle with a separately measured
    input before rerunning.

    Examples
    --------
    A malformed graph with a link back to its own root must stop traversal.

    >>> from pynbodyext.calculate.result.exceptions import CycleError
    >>> from pynbodyext.calculate.result.result import Result, ResultNode
    >>> from pynbodyext.calculate.result.query import ResultQuery
    >>> root = ResultNode("root", kind="property", signature=())
    >>> root.children.append("root")
    >>> graph = Result(None, root=root, nodes={"root": root})
    >>> try:
    ...     ResultQuery.walk_depth_first(graph)
    ... except CycleError:
    ...     rejected = True
    ... else:
    ...     rejected = False
    >>> assert rejected
    """
