"""Every extension registry the bins package has, in one place.

``BinsRegistry`` is the bundle callers see; the storage and the rules that guard a
registration live here rather than in the module that happens to *use* the registry.
The axis registries are the case that matters: ``axes.py`` reads them (an axis's
``measure``, its dynamic properties), ``result.py`` subscribes to them, and neither
owns them — so they live here, and the import direction is ``axes -> registries``.
"""

from __future__ import annotations

import logging
import weakref
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from inspect import Signature
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, ClassVar, Literal

from pynbodyext import _assembly

from .statistics import PIPELINE_PARSER, STAT_REGISTRY, PipelineParser, StatRegistry

if TYPE_CHECKING:
    from collections.abc import MutableMapping

    import numpy as np

    from .result import BinNDResult

BinDerivedCondition = Callable[[Any], bool]
BinDerivedFunc = Callable[[Any], Any]


@dataclass(frozen=True)
class BinDerivedSpec:
    """One derived query: the callback, when it applies, and how far it reaches.

    ``scope`` says which family of queries it answers (``geometry`` for an axis
    property, ``derived`` for a computed one); ``allow_sph`` says whether a
    smoothed render may answer it, which is only true when the callback is a
    per-cell function of its inputs.
    """

    name: str
    func: BinDerivedFunc
    condition: BinDerivedCondition | None = None
    scope: str = "geometry"
    allow_sph: bool = False

    version: Any = 0
    signature: Signature = field(default_factory=Signature)
    method_parameter: str | None = None
    ndim: int | None = None
    axes: tuple[str, ...] = ()
    coordinates: tuple[tuple[str, ...], ...] = ()
    requires: tuple[str, ...] = ()
    particles: tuple[str, ...] = ()
    inputs: Literal["model", "columns", "grid", "particles"] = "model"
    hidden: bool = False
    provider: str | None = field(default=None, compare=False, repr=False)
    _builtin: bool = field(default=False, repr=False)

    @property
    def parameterized(self) -> bool:
        """Query factories can bind settings, including an empty parameter list."""
        return self.inputs != "model"

    def matches(self, props: tuple[Any, ...]) -> bool:
        """Test physical coordinate names before accessing particle data."""
        if self.ndim is not None and len(props) != self.ndim:
            return False
        if self.axes and (len(props) != 1 or props[0] not in self.axes):
            return False
        return not self.coordinates or props in self.coordinates

    def is_available(self, bins: Any) -> bool:
        """Accept class lookups and check axis constraints and any condition for a grid instance."""
        if isinstance(bins, type):
            return True
        if (self.ndim is not None or self.axes or self.coordinates) and not self.matches(
            tuple(axis.prop for axis in bins.axes)
        ):
            return False
        return self.condition is None or bool(self.condition(bins))


# ---------------------------------------------------------------------------
# Axis measures
# ---------------------------------------------------------------------------

#: axis alias / prop string -> per-bin measure function
AXIS_MEASURES: dict[str, Callable[[Any], np.ndarray]] = {}

#: named measure type -> per-bin measure function (``spherical_shell``, ...)
AXIS_MEASURE_TYPES: dict[str, Callable[[Any], np.ndarray]] = {
    "spherical_shell": lambda axis: axis.shell_volume,
    "annulus": lambda axis: axis.annulus_area,
    "linear": lambda axis: axis.widths,
}

#: live ``BinNDResult`` instances to tell when a measure type is redefined; each
#: exposes ``_on_axis_measure_change(name, name) -> (count, names)``
MEASURE_SUBSCRIBERS: weakref.WeakSet = weakref.WeakSet()

#: dynamic axis property -> evaluator (``center``, ``min``, ``width``, ...)
AXIS_PROPERTIES: dict[str, Callable[[Any], Any]] = {
    "min": lambda axis: axis.mins[0:1],
    "max": lambda axis: axis.maxs[-1:],
    "center": lambda axis: 0.5 * (axis.min + axis.max),
    "width": lambda axis: axis.max - axis.min,
}


def register_axis_property(name: str, func: Callable[[Any], Any], *, overwrite: bool = False) -> None:
    """Add *func* as the evaluator of the ``axis.<name>`` property."""
    _assembly.require_explicit_registration("axis properties")
    if not overwrite and name in AXIS_PROPERTIES:
        raise KeyError(f"Axis property {name!r} is already registered.")
    replacing = name in AXIS_PROPERTIES
    AXIS_PROPERTIES[name] = func
    if replacing:
        invalidate_extensions()


def register_axis_measure(alias: str, func: Callable[[Any], np.ndarray], *, overwrite: bool = False) -> None:
    """Register a physical measure for one axis alias (or prop string)."""
    _assembly.require_explicit_registration("axis measures")
    if not overwrite and alias in AXIS_MEASURES:
        raise KeyError(f"Axis measure for alias {alias!r} is already registered.")
    AXIS_MEASURES[alias] = func
    _notify_measure_change(alias)


def register_measure_type(name: str, func: Callable[[Any], np.ndarray], *, overwrite: bool = False) -> None:
    """Register a named measure type; redefining one notifies the live results."""
    _assembly.require_explicit_registration("axis measure types")
    if not overwrite and name in AXIS_MEASURE_TYPES:
        raise KeyError(f"Measure type {name!r} is already registered.")
    old_func = AXIS_MEASURE_TYPES.get(name)
    AXIS_MEASURE_TYPES[name] = func
    if overwrite and old_func is not None and old_func is not func:
        _notify_measure_change(name)


def subscribe_measure_changes(owner: Any) -> None:
    """Tell *owner* (a ``BinNDResult``) about redefinitions of a measure type.

    A cached density was computed against *some* measure, so a redefinition makes
    the affected entries wrong; the result drops them through
    ``_on_axis_measure_change``.  A weak set, so a discarded result is not kept
    alive by the registry.
    """
    MEASURE_SUBSCRIBERS.add(owner)


def invalidate_extensions() -> None:
    """A callback override can affect arbitrary downstream columns."""
    for subscriber in list(MEASURE_SUBSCRIBERS):
        subscriber._invalidate_extension_caches()


def _notify_measure_change(name: str) -> None:
    total_cleared = 0
    all_cleared: list[str] = []
    for subscriber in list(MEASURE_SUBSCRIBERS):
        try:
            cleared, names = subscriber._on_axis_measure_change(name, name)
        except Exception:  # noqa: BLE001 - one broken subscriber must not stop the others
            continue
        total_cleared += cleared
        all_cleared.extend(names)
    if total_cleared > 0:
        unique = sorted(set(all_cleared))
        logging.getLogger("pynbody").warning(
            "Measure type %r redefined (overwrite=True). Cleared %d cached entr%s: %s.",
            name,
            total_cleared,
            "y" if total_cleared == 1 else "ies",
            ", ".join(unique),
        )


def density_base(key: str) -> str | None:
    """Resolve the same density shorthand for registration, recipes and live execution."""
    # The suffix after @ names one weight column, even when it ends in .density.
    if "@" in key:
        return None
    if key == "density":
        return "mass"
    if key.endswith(".density"):
        base = key.removesuffix(".density")
        if base and not base.endswith("."):
            return base
    return None


class DerivedRegistry:
    """Per-class derived-property registry used by ``BinNDResult.derived``."""

    def __init__(self) -> None:
        self._specs: dict[type, dict[str, BinDerivedSpec]] = {}

    def _declarations(self, owner_cls: type) -> MutableMapping[str, BinDerivedSpec]:
        """Read declarations made earlier in the same family transaction."""
        buckets = _assembly.declarations(self._specs)
        return _assembly.declarations(buckets.setdefault(owner_cls, {}))

    def register(
        self,
        owner_cls: type,
        fn: Callable[[Any], Any] | str | None = None,
        *,
        name: str | None = None,
        scope: str = "derived",
        condition: Any = None,
        overwrite: bool = False,
        _builtin: bool = False,
        **options: Any,
    ) -> Any:
        """Register a derived field directly or by decorator while protecting reserved query names."""
        if isinstance(fn, str):
            name, fn = fn, None

        def decorator(func: Callable[[Any], Any]) -> Callable[[Any], Any]:
            query_name = func.__name__ if name is None else name
            if not isinstance(query_name, str) or not query_name.isidentifier():
                raise ValueError(f"Derived field {query_name!r} must be an identifier.")
            # A provider may trigger the first import of the built-ins, then
            # reuse a built-in function under an alias. Only the original
            # declaration belongs to the host.
            builtin = _builtin and func.__module__ == __package__ + ".builtins.basic"
            provider = None if builtin else _assembly.current_provider()
            if not builtin and self is DEFAULT_REGISTRY.derived:
                source = provider or func.__module__
                _assembly.check_source(source, "bin_derived")
                _assembly.check_source(func.__module__, "bin_derived")
                if not (source or "").startswith("pynbodyext.extensions.bin_derived."):
                    _assembly.ensure("bin_derived")
            # The built-in declaration supplies density's discovery metadata.
            declares_density = (
                builtin
                and query_name == "density"
                and not overwrite
                and self is DEFAULT_REGISTRY.derived
                and owner_cls is DEFAULT_REGISTRY.result_type
            )
            if query_name == "density" and not declares_density:
                raise ValueError(f"Derived field {query_name!r} conflicts with a reserved bin query.")
            bucket = self._specs.setdefault(owner_cls, {}) if builtin else self._declarations(owner_cls)
            previous = bucket.get(query_name)
            # Built-ins have plain-string recipes. Unversioned callbacks use
            # opaque, session-only identities.
            settings = options.copy()
            if "version" not in settings:
                settings["version"] = 0 if builtin else object()
                if previous is not None and not overwrite and previous.func is func and not previous.parameterized:
                    settings["version"] = previous.version
            spec = BinDerivedSpec(
                name=query_name,
                func=func,
                scope=scope,
                condition=condition,
                provider=provider,
                _builtin=builtin,
                **settings,
            )
            if previous is not None and (not overwrite or provider is not None):
                if previous.func is func and previous == spec:
                    return func
                raise KeyError(f"BinNDResult derived property {query_name!r} is already registered.")
            bucket[query_name] = spec
            if previous is not None:
                invalidate_extensions()
            return func

        return decorator if fn is None else decorator(fn)

    def declared(self, name: str) -> BinDerivedSpec:
        """Return a newly declared factory's settings without triggering discovery."""
        return self._declarations(DEFAULT_REGISTRY.result_type)[name]

    def get(self, owner: BinNDResult | type[BinNDResult], key: str) -> BinDerivedSpec | None:
        """Find the first available field definition in the grid's method resolution order."""
        if self is DEFAULT_REGISTRY.derived and key.isidentifier():
            existing = self._specs.get(DEFAULT_REGISTRY.result_type, {}).get(key)
            if existing is None or not existing._builtin:
                _assembly.ensure("bin_derived")
        for cls in self._mro(owner):
            spec = self._specs.get(cls, {}).get(key)
            if spec is not None and spec.is_available(owner):
                return spec
        return None

    def keys(self, owner: BinNDResult | type[BinNDResult]) -> list[str]:
        """List visible, applicable derived fields across the grid's class hierarchy in sorted order."""
        if self is DEFAULT_REGISTRY.derived:
            _assembly.ensure("bin_derived")
        out: set[str] = set()
        for cls in self._mro(owner):
            out.update(
                n for n, spec in self._specs.get(cls, {}).items() if not spec.hidden and spec.is_available(owner)
            )
        return sorted(out)

    def definitions(self, owner: type[BinNDResult]) -> Mapping[str, BinDerivedSpec]:
        """Snapshot all committed columns, including hidden ones, in lookup precedence order."""
        if self is DEFAULT_REGISTRY.derived:
            _assembly.ensure("bin_derived")
        definitions: dict[str, BinDerivedSpec] = {}
        for cls in reversed(self._mro(owner)):
            definitions.update(self._specs.get(cls, {}))
        return MappingProxyType(definitions)

    @staticmethod
    def _mro(owner: Any) -> list[type]:
        return owner.mro() if isinstance(owner, type) else type(owner).mro()


class BinsRegistry:
    """Bundle of the bins extension registries (single source of truth)."""

    # The result host replaces the descriptor upon initialization. Other hosts
    # can import the query protocol without constructing any grids.
    if TYPE_CHECKING:
        result_type: ClassVar[type[BinNDResult]]
    else:

        class _ResultType:
            def __get__(self, instance: Any, owner: type) -> type:
                return _assembly.ensure_result()

        result_type = _ResultType()

    def __init__(self, *, stat: StatRegistry | None = None, pipeline: PipelineParser | None = None) -> None:
        self.derived = DerivedRegistry()
        self.stat = stat or StatRegistry(list(STAT_REGISTRY._classes))
        self.pipeline = pipeline or PipelineParser(dict(PIPELINE_PARSER._transforms), self.stat)

    @property
    def algorithms(self) -> Any:
        """The bin-algorithm registry (``{name: (values, nbins, vmin, vmax) -> edges}``)."""
        from ._axis_edges import BIN_ALGORITHMS

        return BIN_ALGORITHMS

    @property
    def measures(self) -> Any:
        """The axis-measure registry (keyed by axis alias / prop string)."""
        return AXIS_MEASURES

    @property
    def measure_types(self) -> Any:
        """The named axis-measure-type registry (``spherical_shell``, ``annulus``, ...)."""
        return AXIS_MEASURE_TYPES

    @property
    def axis_properties(self) -> Any:
        """The dynamic axis-property registry (name -> evaluator callable)."""
        return AXIS_PROPERTIES

    def register_derived(
        self,
        fn: Callable[[Any], Any] | str | None = None,
        *,
        name: str | None = None,
        scope: str = "derived",
        condition: Any = None,
        overwrite: bool = False,
        **options: Any,
    ) -> Any:
        """Register a derived field on this registry's result type with its scope and conditions."""
        return self.derived.register(
            self.result_type, fn, name=name, scope=scope, condition=condition, overwrite=overwrite, **options
        )

    def definition(self, name: str) -> BinDerivedSpec | None:
        """Look up a derived field definition by name for this registry's result type."""
        return self.derived.get(self.result_type, name)

    def derived_keys(self) -> list[str]:
        """List visible derived keys for the registry's result type."""
        return self.derived.keys(self.result_type)

    def derived_definitions(self) -> Mapping[str, BinDerivedSpec]:
        """Snapshot all registered columns without evaluating live availability conditions.

        Returns
        -------
        Mapping
            Read-only mapping of names to definitions, including factory-only columns.

        Notes
        -----
        Use this snapshot to inspect declarations. Use queries.names() on a plan
        or result to suggest visible columns compatible with a particular grid.
        Later registrations do not change an existing snapshot.

        Examples
        --------
        >>> from pynbodyext.calculate.bins.registries import DEFAULT_REGISTRY
        >>> columns = DEFAULT_REGISTRY.derived_definitions()
        >>> assert columns["count"] is DEFAULT_REGISTRY.definition("count")
        """
        return self.derived.definitions(self.result_type)


# Shared registry used by the public decorators and grid lookups.
DEFAULT_REGISTRY = BinsRegistry(stat=STAT_REGISTRY, pipeline=PIPELINE_PARSER)
DEFAULT_REGISTRY.pipeline.on_override = invalidate_extensions
