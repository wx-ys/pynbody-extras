"""Enums and normalized string kinds used by calculator nodes.

This module centralizes the small set of enums and string-normalization helpers
used throughout the calculator framework.  These values make execution and
result behavior more explicit and easier to inspect.

What This Module Defines
------------------------
The main exported concepts are:

- :class:`NodeStatus` for result-node state such as pending, ok, and error
- :class:`RecordPolicy` for controlling stored raw/public values
- :class:`EffectPolicy` for side-effect classification
- :class:`CachePolicy` for runtime cache behavior
- :class:`ErrorPolicy` for run-level error handling
- :class:`RevertPolicy` for transform cleanup behavior
- :class:`BuiltinKinds` and :func:`normalize_kind` for node kind labels

Why These Enums Matter
----------------------
These enums encode framework decisions that would otherwise appear as ad hoc
strings or booleans scattered across the codebase.  Using explicit enum values
makes APIs clearer and debugging easier.

For example:

- ``RecordPolicy.FULL`` means a node keeps raw and public values
- ``ErrorPolicy.COLLECT_PARTIAL`` allows a pipeline to retain successful outputs
  even if one child fails
- ``RevertPolicy.NEVER`` keeps a transform applied after a scoped run

Common Usage Examples
---------------------
A calculator can override how much result data is retained::

    calc = calc.record(RecordPolicy.FULL)

Run-level error handling can also be controlled explicitly::

    result = calc.run(sim, errors=ErrorPolicy.COLLECT)

Transforms can opt out of automatic cleanup::

    shifted = shift.revert(RevertPolicy.NEVER)

Node Kinds
----------
Node kinds are short normalized strings used for display, signatures, and
result inspection.  Most users rely on the built-in kinds supplied by
:class:`BuiltinKinds`, while custom framework extensions may define additional
kinds that still satisfy the normalization rules.

Normalization Helpers
---------------------
The helper functions such as :func:`normalize_kind`,
:func:`normalize_error_policy`, and :func:`normalize_revert_policy` convert
friendly user input into validated enum values.

This is why public APIs can often accept either an enum value or a string.

When This Module Matters
------------------------
This module is most relevant when you are:

- writing new calculator subclasses
- customizing result retention behavior
- tuning error-handling behavior for larger pipelines
- reasoning about transform cleanup and mutability

Notes
-----
Most end users do not need to import this module often, but it is useful to
understand because many public APIs accept or expose these enum values directly.
"""

from __future__ import annotations

import re
from enum import Enum
from typing import Final, TypeAlias

NodeKind: TypeAlias = str

_NODE_KIND_RE = re.compile(r"^[a-z][a-z0-9_.:-]*$")


class BuiltinKinds:
    """Built-in node kind strings.

    See Also
    --------
    normalize_kind : Validate custom labels.

    Notes
    -----
    Use PROPERTY for a measured value, FILTER for a mask, TRANSFORM for a
    coordinate change and BINND for binned data. COMBINED and OP identify
    compositions. CALCULATOR is the default for an unspecified kind.

    Examples
    --------
    Use a built-in category to recognize a property before evaluating it.

    >>> from pynbodyext.calculate.result.enums import BuiltinKinds
    >>> from pynbodyext.properties import ParamSum
    >>> assert ParamSum("mass").kind == BuiltinKinds.PROPERTY
    >>> assert BuiltinKinds.PROPERTY != BuiltinKinds.FILTER
    """

    CALCULATOR: Final[NodeKind] = "calculator"
    FILTER: Final[NodeKind] = "filter"
    TRANSFORM: Final[NodeKind] = "transform"
    PROPERTY: Final[NodeKind] = "property"
    BINND: Final[NodeKind] = "binnd"
    COMBINED: Final[NodeKind] = "combined"
    OP: Final[NodeKind] = "op"


def normalize_kind(kind: str | None, default: NodeKind = BuiltinKinds.CALCULATOR) -> NodeKind:
    """Normalize and validate a node kind string.

    Parameters
    ----------
    kind : str or None
        Label normalized by trimming and lowercasing.
    default : str
        Value returned unchanged on None or an empty label.

    Returns
    -------
    str
        A non-empty label starts with a lowercase ASCII letter and may contain
        letters, digits or the characters `_.:-`.

    Raises
    ------
    ValueError
        If the normalized label violates the naming rule.

    Notes
    -----
    After whitespace removal at the ends and lowercasing, labels must match
    [a-z][a-z0-9_.:-]* in full. Missing or blank input returns the supplied default
    directly. Choose an already canonical default for consistent reporting.

    Examples
    --------
    >>> from pynbodyext.calculate.result.enums import normalize_kind
    >>> normalize_kind("  Gas.Flux ")
    'gas.flux'
    """
    if kind is None:
        return default
    value = kind.strip().lower()
    if not value:
        return default
    if not _NODE_KIND_RE.fullmatch(value):
        raise ValueError(f"Invalid node kind {kind!r}. Expected pattern: ^[a-z][a-z0-9_.:-]*$")
    return value


class NodeStatus(str, Enum):
    """Execution status for a result node.

    See Also
    --------
    ErrorPolicy : Decide how a failed node affects the surrounding run.

    Notes
    -----
    A node starts PENDING. Read its output on OK and inspect the recorded
    exception on ERROR before using dependent values.

    Examples
    --------
    Use a two-star snapshot sim with masses 1 and 3 Msol. Inspect the root before
    consuming its measured value.

    >>> from pynbodyext.calculate.result.enums import NodeStatus
    >>> from pynbodyext.properties import ParamSum
    >>> result = ParamSum("mass").run(sim)
    >>> assert result.root.status is NodeStatus.OK
    >>> assert float(result.value.in_units("Msol")) == 4
    """

    PENDING = "pending"
    OK = "ok"
    ERROR = "error"


class RecordPolicy(str, Enum):
    """Policy controlling how much node value data is retained.

    See Also
    --------
    CachePolicy : Control reuse during execution.

    Notes
    -----
    FULL keeps raw and public values. SUMMARY limits the retained payload,
    NONE disables value retention and ERROR_ONLY targets failures. Select
    retention separately from runtime reuse.

    Examples
    --------
    Use a two-star snapshot sim with masses 1 and 3 Msol. Request full retention
    when a later audit needs the node value.

    >>> from pynbodyext.calculate.result.enums import RecordPolicy
    >>> from pynbodyext.properties import ParamSum
    >>> result = ParamSum("mass").record(RecordPolicy.FULL).run(sim)
    >>> assert result.root.record.stored_value
    >>> assert float(result.root.record.value.in_units("Msol")) == 4
    """

    NONE = "none"
    SUMMARY = "summary"
    FULL = "full"
    ERROR_ONLY = "error_only"


class EffectPolicy(str, Enum):
    """Side-effect classification for cache and execution decisions.

    See Also
    --------
    RevertPolicy : Choose when to undo a transformation.

    Notes
    -----
    Use PURE for a function of the inputs, CONTEXTUAL for a dependence on
    execution state and MUTATING when the calculation changes its input.
    Declare transformations accurately before enabling cache reuse.

    Examples
    --------
    Inspect the declared effect before assuming a node is a pure function of its
    arguments.

    >>> from pynbodyext.calculate.result.enums import EffectPolicy
    >>> from pynbodyext.properties import ParamSum
    >>> plan = ParamSum("mass")
    >>> assert plan.effect is EffectPolicy.CONTEXTUAL
    """

    PURE = "pure"
    CONTEXTUAL = "contextual"
    MUTATING = "mutating"


class CachePolicy(str, Enum):
    """Runtime cache storage policy for a calculator node.

    See Also
    --------
    EffectPolicy : Declare how a node interacts with its input.

    Notes
    -----
    AUTO delegates to the runtime, FULL requests storage, SMALL_ONLY bounds
    which values qualify and NONE opts out. Side effects can still preclude
    reuse.

    Examples
    --------
    Inspect whether an ordinary measurement delegates cache eligibility to the
    runtime. AUTO alone does not guarantee a cache hit.

    >>> from pynbodyext.calculate.result.enums import CachePolicy
    >>> from pynbodyext.properties import ParamSum
    >>> plan = ParamSum("mass")
    >>> assert plan.cache_policy is CachePolicy.AUTO
    """

    AUTO = "auto"
    FULL = "full"
    NONE = "none"
    SMALL_ONLY = "small_only"


class ErrorPolicy(str, Enum):
    """Run-level error handling policy.

    See Also
    --------
    NodeStatus : Inspect success or failure per node.

    Notes
    -----
    RAISE propagates a failure. COLLECT records it in the result tree.
    COLLECT_PARTIAL allows successful outputs of a failed pipeline to be
    retained. Check node status before consuming a partial result.

    Examples
    --------
    Use a two-star snapshot sim with masses 1 and 3 Msol. Collect a missing-field
    failure and check it before using the value.

    >>> from pynbodyext.calculate.result.enums import ErrorPolicy
    >>> from pynbodyext.properties import ParamSum
    >>> failed = ParamSum("missing_example_field").run(sim, errors=ErrorPolicy.COLLECT)
    >>> assert failed.has_errors()
    >>> assert failed.root.run.error is not None
    """

    RAISE = "raise"
    COLLECT = "collect"
    COLLECT_PARTIAL = "collect_partial"


def normalize_error_policy(value: ErrorPolicy | str) -> ErrorPolicy:
    """Return an :class:`ErrorPolicy` from an enum or string value.

    Returns
    -------
    ErrorPolicy
        Existing member or one resolved from its exact string value.

    Raises
    ------
    ValueError
        If the supplied string is unknown.

    Notes
    -----
    The run policy determines whether an exception propagates or is recorded. A pipeline
    using collect_partial can retain successful sibling outputs. Check the recorded
    errors before treating the returned mapping as complete.

    Examples
    --------
    >>> from pynbodyext.calculate.result.enums import ErrorPolicy, normalize_error_policy
    >>> assert normalize_error_policy("collect") is ErrorPolicy.COLLECT
    """
    return value if isinstance(value, ErrorPolicy) else ErrorPolicy(value)


class RevertPolicy(str, Enum):
    """Policy controlling transform cleanup.

    See Also
    --------
    normalize_revert_policy : Interpret a boolean or serialized setting.

    Notes
    -----
    ALWAYS requests cleanup after scoped execution. NEVER keeps changes
    applied, so subsequent measurements see the transformed coordinates.

    Examples
    --------
    Check how Boolean transform settings are normalized before mutating a
    snapshot.

    >>> from pynbodyext.calculate.result.enums import RevertPolicy
    >>> from pynbodyext.calculate.result.enums import normalize_revert_policy
    >>> assert normalize_revert_policy(True) is RevertPolicy.ALWAYS
    >>> assert normalize_revert_policy(False) is RevertPolicy.NEVER
    """

    ALWAYS = "always"
    NEVER = "never"


def normalize_revert_policy(value: RevertPolicy | str | bool) -> RevertPolicy:
    """Return a :class:`RevertPolicy` from an enum, string, or bool.

    Returns
    -------
    RevertPolicy
        True maps to ALWAYS and False to NEVER. Enum values pass through and
        strings must match a member value exactly.

    Notes
    -----
    Scoped execution uses the policy to decide whether to clean up reversible frame
    changes. False can leave the input transformed for subsequent measurements. True
    requests restoration but cannot make an irreversible operation reversible.

    Examples
    --------
    >>> from pynbodyext.calculate.result.enums import RevertPolicy, normalize_revert_policy
    >>> assert normalize_revert_policy(True) is RevertPolicy.ALWAYS
    """
    if isinstance(value, RevertPolicy):
        return value
    if isinstance(value, bool):
        return RevertPolicy.ALWAYS if value else RevertPolicy.NEVER
    return RevertPolicy(value)
