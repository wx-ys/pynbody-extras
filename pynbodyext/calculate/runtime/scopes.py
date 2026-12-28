"""Scope helpers for filter/transform composition.

This module defines immutable scope objects used to apply filters and
transforms before a calculator runs.

In day-to-day usage, scope is usually created implicitly via fluent APIs such
as ``calc.filter(...)`` and ``calc.transform(...)``. This module provides the
explicit model behind that behavior.

Scope Model
-----------
A scope describes preprocessing applied to a calculator:

- zero or more transforms in order
- optional composed filter
- selected revert policy

This lets one base calculator be reused across many scoped views without
mutating the calculator itself.

Public Types
------------
- :class:`Scope` as a user-facing scope builder
- :class:`ScopeSpec` as the immutable internal representation
- :class:`TransformScope` for transform-focused scope composition

Common Usage
------------
Fluent style (most common)::

    hot_mass = ParamSum("mass").filter(TemperatureAbove(1.0e5))
    centred_kappa = KappaRot().transform(ShiftPosTo("ssc"))

Explicit reusable scope::

    aperture = Scope(filter=TemperatureAbove(1.0e5))
    hot_mass = aperture.apply(ParamSum("mass"))
    hot_temp = aperture.apply(MeanTemperature())

Notes
-----
Prefer fluent calculator APIs for one-off usage. Use explicit :class:`Scope`
objects when the same preprocessing preset should be shared across many
calculators.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from pynbodyext.calculate.display import InfoView, compact_repr, display_value
from pynbodyext.calculate.interfaces import make_node
from pynbodyext.calculate.result.enums import BuiltinKinds, RevertPolicy, normalize_revert_policy

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from pynbodyext.calculate.nodes.base import CalculatorBase
    from pynbodyext.calculate.nodes.filters import FilterBase
    from pynbodyext.calculate.nodes.transforms import TransformBase


def _transform_labels(spec: ScopeSpec) -> str:
    groups = []
    for transform in spec.transforms:
        steps = " -> ".join(transform._step_labels())
        if transform.name and transform.name != steps:
            steps = f"{transform.name} ({steps})"
        groups.append(steps)
    return " -> ".join(groups)


def _filter_label(filt: FilterBase) -> str:
    return filt.name or compact_repr(filt)


def _scope_rows(spec: ScopeSpec) -> list[tuple[str, Any]]:
    """Rows describing a scope; shared by :class:`ScopeSpec` and :class:`Scope`.

    Both objects used to build their own table, and disagreed: ``Scope`` showed
    the number of transforms where ``ScopeSpec`` showed their names.
    """
    return [
        ("transforms", _transform_labels(spec) or "-"),
        ("filter", _filter_label(spec.filter) if spec.filter is not None else "-"),
        ("revert", display_value(spec.revert_policy)),
    ]


@dataclass(frozen=True, slots=True)
class ScopeSpec(InfoView):
    """Immutable scope specification used internally by bound calculators.

    Attributes
    ----------
    transforms : tuple[TransformBase[Any], ...]
        Ordered frame changes carried by the bound calculation.
    filter : FilterBase or None
        Optional particle predicate evaluated for the scope.
    revert_policy : RevertPolicy
        Cleanup policy for reversible changes, defaulting to ALWAYS.

    See Also
    --------
    pynbodyext.calculate.Pipeline : Share a scope across multiple outputs.

    Notes
    -----
    Appending a transform preserves the preceding steps and adding a filter intersects
    its mask with existing criteria. Combining scopes retains a request to leave
    transforms applied if either scope specifies NEVER.

    Examples
    --------
    Add a family filter without changing the original scope.

    >>> from pynbodyext.calculate import ScopeSpec
    >>> from pynbodyext.filters import FamilyFilter
    >>> original = ScopeSpec()
    >>> subset = original.with_filter(FamilyFilter("gas"))
    >>> assert original.filter is None and subset.signature() != original.signature()
    """

    transforms: tuple[TransformBase[Any], ...] = ()
    filter: FilterBase | None = None
    revert_policy: RevertPolicy = RevertPolicy.ALWAYS

    def with_filter(self, filt: FilterBase) -> ScopeSpec:
        """Return a copy with ``filt`` composed into the scope."""
        merged = filt if self.filter is None else self.filter & filt
        return ScopeSpec(transforms=self.transforms, filter=merged, revert_policy=self.revert_policy)

    def with_transform(
        self, transform: TransformBase[Any], *, revert: RevertPolicy | str | bool | None = None
    ) -> ScopeSpec:
        """Return a copy with a transform appended to the scope."""
        if transform.kind != BuiltinKinds.TRANSFORM:
            raise TypeError(f"ScopeSpec transforms must be transform nodes, got {type(transform)!r}")
        if revert is None:
            policy = self.revert_policy
        elif self.revert_policy == RevertPolicy.NEVER:
            policy = RevertPolicy.NEVER
        else:
            policy = normalize_revert_policy(revert)
        return ScopeSpec(transforms=(*self.transforms, transform), filter=self.filter, revert_policy=policy)

    def compose(self, child: ScopeSpec) -> ScopeSpec:
        """Compose this scope with a child scope."""
        merged_filter = self.filter
        if child.filter is not None:
            merged_filter = child.filter if merged_filter is None else merged_filter & child.filter
        policy = (
            RevertPolicy.NEVER
            if RevertPolicy.NEVER in (self.revert_policy, child.revert_policy)
            else RevertPolicy.ALWAYS
        )
        return ScopeSpec(transforms=(*self.transforms, *child.transforms), filter=merged_filter, revert_policy=policy)

    def as_transform(self) -> TransformBase[Any] | None:
        """Return the transform component as a single transform node."""
        if not self.transforms:
            return None
        if len(self.transforms) == 1:
            return self.transforms[0]
        return make_node("chain_transforms", *self.transforms)

    def dependencies(self) -> list[CalculatorBase[Any, Any]]:
        """List the scope's transforms in order followed by its optional filter."""
        deps: list[CalculatorBase[Any, Any]]
        deps = list(self.transforms)
        if self.filter is not None:
            deps.append(self.filter)
        return deps

    def signature(self) -> tuple[Any, ...]:
        """Return the structural signature for this scope."""
        return (
            "scope",
            tuple(transform.signature() for transform in self.transforms),
            self.filter.signature() if self.filter is not None else None,
            self.revert_policy.value,
        )

    @property
    def is_empty(self) -> bool:
        """Whether this scope contains no transforms, filters, or policy changes."""
        return not self.transforms and self.filter is None and self.revert_policy == RevertPolicy.ALWAYS

    @property
    def should_revert(self) -> bool:
        """Whether scoped transforms should be cleaned up automatically."""
        return self.revert_policy == RevertPolicy.ALWAYS

    def short_label(self) -> str:
        """Return a compact human-readable scope label."""
        parts: list[str] = []
        if self.transforms:
            parts.append(f"transform={_transform_labels(self)}")
        if self.filter is not None:
            parts.append(f"filter={_filter_label(self.filter)}")
        if self.revert_policy != RevertPolicy.ALWAYS:
            parts.append(f"revert={self.revert_policy.value}")
        return ", ".join(parts) if parts else "empty"

    def __repr__(self) -> str:
        return f"ScopeSpec({self.short_label()})"

    def _display_rows(self) -> list[tuple[str, Any]]:
        return _scope_rows(self)


class Scope(InfoView):
    """User-facing scope builder for filters and transforms.

    Parameters
    ----------
    transform, transforms : CalculatorBase, optional
        Transform node or sequence of transform nodes to apply before the
        target calculator.
    filter : FilterBase, optional
        Filter applied to the active simulation view.
    revert_policy : RevertPolicy, str, or bool, default: RevertPolicy.ALWAYS
        Whether transform cleanup should run after the scoped calculation.

    Notes
    -----
    Transforms establish the frame in the supplied order before the particle filter is
    evaluated. A radial cut therefore depends on any preceding shift of the origin. The
    revert policy controls whether reversible changes persist after the scoped
    calculation.

    Examples
    --------
    Measure the stellar contribution of a mixed snapshot sim.

    >>> from pynbodyext.calculate import Scope
    >>> from pynbodyext.filters import FamilyFilter
    >>> from pynbodyext.properties import ParamSum
    >>> stars = Scope(filter=FamilyFilter("star"))
    >>> assert stars.apply(ParamSum("mass"))(sim) == sim.star["mass"].sum()
    """

    def __init__(
        self,
        *,
        transform: TransformBase[Any] | None = None,
        transforms: Sequence[TransformBase[Any]] | None = None,
        filter: FilterBase | None = None,
        revert_policy: RevertPolicy | str | bool = RevertPolicy.ALWAYS,
    ) -> None:
        if transform is not None and transforms is not None:
            raise ValueError("Use either transform= or transforms=, not both.")
        spec = ScopeSpec(revert_policy=normalize_revert_policy(revert_policy))
        for item in () if transforms is None else transforms:
            spec = spec.with_transform(item)
        if transform is not None:
            spec = spec.with_transform(transform)
        if filter is not None:
            spec = spec.with_filter(filter)
        self.spec = spec

    @classmethod
    def from_spec(cls, spec: ScopeSpec) -> Scope:
        """Create a user-facing scope from an existing specification."""
        obj = cls()
        obj.spec = spec
        return obj

    def filter(self, filt: FilterBase) -> Scope:
        """Return a copy with ``filt`` added to the scope."""
        return Scope.from_spec(self.spec.with_filter(filt))

    def transform(self, transform: TransformBase[Any], *, revert: RevertPolicy | str | bool | None = None) -> Scope:
        """Return a copy with ``transform`` appended to the scope."""
        return Scope.from_spec(self.spec.with_transform(transform, revert=revert))

    def compose(self, child: Scope | ScopeSpec) -> Scope:
        """Compose this scope with another scope or specification."""
        child_spec = child.spec if isinstance(child, Scope) else child
        return Scope.from_spec(self.spec.compose(child_spec))

    def apply(self, calculator: CalculatorBase[Any, Any]) -> CalculatorBase[Any, Any]:
        """Apply this scope to ``calculator`` and return a same-type calculator.

        The returned calculator is a shallow clone whose :attr:`scope` is composed
        with this scope, so ``isinstance(result, type(calculator))`` holds.

        Examples
        --------
        >>> scoped = Scope(filter=TemperatureAbove(1.0e5)).apply(ParamSum("mass"))
        >>> scoped.scope.filter is not None
        True
        """
        scope = self.spec.compose(getattr(calculator, "scope", ScopeSpec()))
        if scope.is_empty:
            return calculator
        return calculator._clone(scope=scope)

    def pipeline(
        self, outputs: Mapping[str, CalculatorBase[Any, Any]], *, name: str | None = None
    ) -> CalculatorBase[dict[str, Any], dict[str, Any]]:
        """Build a :class:`Pipeline` and apply this scope to it."""
        return self.apply(make_node("pipeline", outputs, name=name))

    def signature(self) -> tuple[Any, ...]:
        """Return the structural signature for this scope object."""
        return ("scope_object", self.spec.signature())

    def __repr__(self) -> str:
        return "Scope()" if self.spec.is_empty else f"Scope({self.spec.short_label()})"

    def _repr_pretty_(self, printer: Any, cycle: bool) -> None:
        printer.text("Scope(...)" if cycle else repr(self))

    def _display_rows(self) -> list[tuple[str, Any]]:
        return _scope_rows(self.spec)


TransformScope = Scope
