"""Declarative parameter helpers for dataclass-style calculators.

This module defines :class:`Param`, :class:`ParamSpec`, and :class:`ParamView`,
which support declarative calculator definitions built with
:meth:`CalculatorBase.dataclass` or :func:`dataclass_calc`.

Use this module when you want constructor fields to declare whether they are:

- dynamic runtime-resolved inputs
- static configuration values
- part of the calculator signature
- associated with a simulation field for unit-aware resolution

Most users encounter :class:`Param` first.

Basic Example
-------------
Given a centred stellar snapshot with positions in kpc and masses in Msol,
sum the mass inside a spherical aperture using dataclass-style fields::

    from pynbodyext.calculate import Param, PropertyBase


    @PropertyBase.dataclass
    class MassInsideRadius(PropertyBase[float]):
        radius: Param[float] = Param(field_name="r")
        field: str = Param.static(default="mass")

        def calculate(self, sim, params=None):
            mask = sim["r"] < params.radius
            return float(sim[params.field][mask].sum())


    result = MassInsideRadius("10 kpc", field="mass").run(sim.star)
    print(result.value)

In this example, ``radius`` is resolved dynamically in the units of ``r``,
while ``field`` is a fixed column name. The scalar result uses the selected
column's current units.

Dynamic Versus Static Fields
----------------------------
A :class:`Param` field is dynamic by default. This means it may accept:

- a literal value
- a callable resolved at run time
- another calculator whose public value is needed first

Use ``Param.static`` to keep a field fixed during runtime parameter resolution.

For example::

    label: str = Param.static(default="mass")

Signature Control
-----------------
Use ``signature=False`` for fields that should not affect calculator identity,
such as display-only labels or cosmetic options::

    label: str = Param.static(default="mass", signature=False)

ParamView
---------
Resolved parameters are usually presented to the calculator as a
:class:`ParamView`. It supports both attribute and item access::

    def calculate(self, sim, params=None):
        radius = params.radius
        same_radius = params["radius"]
        return float(sim["mass"][sim["r"] < radius].sum())

When To Use This Module
-----------------------
Reach for declarative fields when a calculator has several constructor
arguments and you want the class definition itself to show which ones are
runtime-resolved, unit-aware, or static.

For very small calculators, a manual ``__init__`` plus
``dynamic_param_specs`` may still be simpler.

Notes
-----
If a dataclass-style calculator is not resolving parameters as expected,
inspect the collected parameter specs and the dynamic resolution helpers in
:mod:`.params`.

If a field seems to affect caching unexpectedly, check whether its
``signature`` setting matches the intended identity semantics.
"""

from __future__ import annotations

import contextlib
import inspect
import sys
from dataclasses import MISSING, Field, dataclass, field, fields, is_dataclass
from typing import TYPE_CHECKING, Any, Generic, Literal, TypeAlias, TypeVar, get_origin, overload

from pynbodyext.calculate.display import InfoView

from .resolution import DynamicParamSpec, dynamic_value_dependencies

if TYPE_CHECKING:
    from collections.abc import Callable

    from pynbodyext.calculate.nodes.base import CalculatorBase

T = TypeVar("T")

if TYPE_CHECKING:
    DynamicParam: TypeAlias = T | Callable[[Any], T] | CalculatorBase[Any, T]


class _ParamField(Field, InfoView):
    """The ``dataclasses.Field`` produced by :class:`Param`, with a readable repr.

    A plain ``dataclasses.Field`` repr leaks dataclass internals (``default_factory``
    sentinels, ``mappingproxy`` metadata, memory addresses).  ``Param`` is a
    user-facing API, so it returns this thin ``Field`` subclass whose repr shows
    only the meaningful parameter attributes — and, through :class:`InfoView`,
    the same attributes as an HTML table in every display style.
    """

    __slots__ = ()

    def _display_title(self) -> str:
        return "Param"

    def _display_rows(self) -> list[tuple[str, Any]]:
        """The meaningful parameter attributes, in display order."""
        rows: list[tuple[str, Any]] = []
        if self.default is not MISSING:
            rows.append(("default", self.default))
        if self.default_factory is not MISSING:
            rows.append(("default_factory", "..."))
        spec = self.metadata.get(_PARAM_METADATA_KEY)
        if spec is not None:
            rows.append(("kind", getattr(spec, "kind", "dynamic")))
            field_name = getattr(spec, "field_name", None)
            if field_name:
                rows.append(("field_name", field_name))
            if getattr(spec, "target_units", None) is not None:
                rows.append(("target_units", spec.target_units))
            if getattr(spec, "signature", True) is False:
                rows.append(("signature", False))
        return rows

    def __repr__(self) -> str:
        parts = ", ".join(f"{key}={value!r}" for key, value in self._display_rows())
        return f"Param({parts})"


def _make_param_field(spec: ParamSpec, default: Any, *, init: bool, kw_only: bool) -> _ParamField:
    """Build a :class:`_ParamField` with the given spec/default (mirrors ``field()``)."""
    kwargs: dict[str, Any] = {"metadata": {_PARAM_METADATA_KEY: spec}, "init": init, "kw_only": kw_only}
    if default is not MISSING:
        kwargs["default"] = default
    base = field(**kwargs)
    # Python 3.14 added a required doc argument to Field.__init__.
    extra: dict[str, Any] = {"doc": base.doc} if hasattr(base, "doc") else {}
    return _ParamField(
        base.default,
        base.default_factory,
        base.init,
        base.repr,
        base.hash,
        base.compare,
        base.metadata,
        base.kw_only,
        **extra,
    )


class Param(Generic[T]):
    """Unified field specifier for declarative calculator parameters.

    Parameters
    ----------
    default : Any, optional
        Default value for the parameter. If not provided, the parameter is required.
    field_name : str, optional
        Simulation field supplying the default target units.
    target_units : Any, optional
        Explicit units taking precedence over the field's units.
    optional_units : bool, default: True
        Allow missing field units when no explicit target is supplied.
    signature : bool, default: True
        Whether this parameter should be included in the calculator's signature for caching and hashing purposes.
    init : bool, default True
        Include this field in the generated constructor.
    kw_only : bool, default False
        Require a keyword when supplying this field to the constructor.

    Notes
    -----
    Declare runtime-resolved fields with Param and fixed configuration with Param.static.
    A dynamic value may depend on the active particle selection or another calculator.
    Keep every setting that changes the physical result in the signature to prevent
    incorrect reuse.

    Examples
    --------
    Combine a dynamic scale with a fixed field name.

    >>> import pynbody
    >>> from pynbodyext.calculate import Param, PropertyBase
    >>> @PropertyBase.dataclass
    ... class ScaledTotal(PropertyBase[float]):
    ...     scale: Param[float] = 1.0
    ...     field: str = "mass"
    ...     def calculate(self, sim, params=None):
    ...         return params.scale * float(sim[params.field].sum())
    >>> sim = pynbody.new(2)
    >>> sim["mass"] = [2., 4.]
    >>> assert ScaledTotal(scale=2.)(sim) == 12
    """

    @overload
    def __new__(
        cls,
        default: DynamicParam[T],
        *,
        field_name: str | None = None,
        target_units: Any | None = None,
        optional_units: bool = True,
        signature: bool = True,
        init: bool = True,
        kw_only: bool = False,
    ) -> Any: ...

    @overload
    def __new__(
        cls,
        *,
        field_name: str | None = None,
        target_units: Any | None = None,
        optional_units: bool = True,
        signature: bool = True,
        init: bool = True,
        kw_only: bool = False,
    ) -> Any: ...

    def __new__(
        cls,
        default: Any = MISSING,
        *,
        field_name: str | None = None,
        target_units: Any | None = None,
        optional_units: bool = True,
        signature: bool = True,
        init: bool = True,
        kw_only: bool = False,
    ) -> Any:
        spec = ParamSpec(
            name="",
            kind="dynamic",
            field_name=field_name,
            target_units=target_units,
            optional_units=optional_units,
            signature=signature,
        )
        return _make_param_field(spec, default, init=init, kw_only=kw_only)

    # ── static() classmethod ─────────────────────────────────────────────────

    @overload
    @classmethod
    def static(cls, default: T, *, signature: bool = True, init: bool = True, kw_only: bool = False) -> T: ...

    @overload
    @classmethod
    def static(cls, *, signature: bool = True, init: bool = True, kw_only: bool = False) -> Any: ...

    @classmethod
    def static(cls, default: Any = MISSING, *, signature: bool = True, init: bool = True, kw_only: bool = False) -> Any:
        """Create a static (non-dynamic) dataclass field specifier."""
        spec = ParamSpec(name="", kind="static", signature=signature)
        return _make_param_field(spec, default, init=init, kw_only=kw_only)


_PARAM_METADATA_KEY = "pynbodyext_calculate_param"

#: Instance attribute holding the field values the constructor was given, before
#: ``__post_init__`` normalised them (see :func:`capture_init_values`).
INIT_VALUES_ATTR = "_init_values"


def capture_init_values(instance: Any) -> None:
    """Record the constructor's field values on *instance*, before normalisation.

    ``__post_init__`` may rewrite a field — ``ShiftPosTo`` turns the string
    ``"ssc"`` into ``CenPos("ssc")`` — after which comparing the live value to the
    declared default can no longer tell "the default was used" from "another
    value was passed".  Decisions that ask "is this parameter at its default?"
    read this snapshot, so ``ShiftPosTo()`` and ``ShiftPosTo("ssc")`` both count
    as all-default.
    """
    instance.__dict__[INIT_VALUES_ATTR] = {
        item.name: getattr(instance, item.name) for item in fields(instance) if item.init
    }


def captured_init_value(instance: Any, name: str) -> tuple[bool, Any]:
    """Return ``(captured, value)``: the constructor value of *name*, if recorded."""
    values = getattr(instance, INIT_VALUES_ATTR, None)
    if isinstance(values, dict) and name in values:
        return True, values[name]
    return False, None


def record_init_value(instance: Any, name: str, value: Any) -> None:
    """Update a recorded constructor value after a clone changed *name*.

    The snapshot is *replaced*, not mutated: ``_clone`` is a shallow copy, so the
    original and the clone share the dict until one of them rebinds it.
    """
    values = instance.__dict__.get(INIT_VALUES_ATTR)
    if isinstance(values, dict) and name in values:
        instance.__dict__[INIT_VALUES_ATTR] = {**values, name: value}


@dataclass(frozen=True, slots=True)
class ParamSpec:
    """Declarative metadata for one calculator constructor field.

    Attributes
    ----------
    name : str
        Public parameter key.
    kind : Literal['static', 'dynamic']
        Parameter category used when resolving the input.
    field_name : str or None
        Simulation field that supplies units for dynamic resolution.
    target_units : Any or None
        Requested units for conversion, if any.
    optional_units : bool
        Whether a value may omit unit information.
    signature : bool
        Whether the field participates in the calculator signature.

    See Also
    --------
    ParamView : Inspect actual parameter values.

    Notes
    -----
    The kind determines whether a hook receives a resolved value or a fixed constructor
    setting. Only dynamic parameters pass their unit metadata to the resolver. Exclude a
    field from the signature only if changing it preserves the measured result.

    Examples
    --------
    >>> from pynbodyext.calculate import ParamSpec
    >>> spec = ParamSpec("radius", "dynamic", field_name="pos", target_units="kpc")
    >>> assert spec.as_dynamic_param_spec().target_units == "kpc"
    """

    name: str
    kind: Literal["static", "dynamic"]
    field_name: str | None = None
    target_units: Any | None = None
    optional_units: bool = True
    signature: bool = True

    def as_dynamic_param_spec(self) -> DynamicParamSpec:
        """Return runtime resolver metadata for dynamic parameters."""
        return DynamicParamSpec(
            field_name=self.field_name, target_units=self.target_units, optional_units=self.optional_units
        )


@dataclass(frozen=True, slots=True)
class ParamView:
    """Attribute and item access wrapper for resolved calculator parameters.

    Attributes
    ----------
    dynamic : dict[str, Any]
        Parameters evaluated in the execution context.
    static : dict[str, Any]
        Configuration values fixed before execution.
    data : dict[str, Any]
        Combined static and resolved dynamic values.

    See Also
    --------
    ParamSpec : Inspect the declaration behind each parameter.

    Notes
    -----
    Construction takes shallow copies of both mappings and merges them with dynamic
    values taking precedence. Use item lookup for names that coincide with attributes of
    the wrapper. Nested arrays remain shared.

    Examples
    --------
    >>> from pynbodyext.calculate import ParamView
    >>> params = ParamView(dynamic={"radius": 3.}, static={"field": "mass"})
    >>> assert params.radius == params["radius"] and params.field == "mass"
    """

    dynamic: dict[str, Any]
    static: dict[str, Any] = field(default_factory=dict)
    data: dict[str, Any] = field(init=False)

    def __post_init__(self) -> None:
        dynamic = dict(self.dynamic)
        static = dict(self.static)
        object.__setattr__(self, "dynamic", dynamic)
        object.__setattr__(self, "static", static)
        object.__setattr__(self, "data", static | dynamic)

    @classmethod
    def from_calculator(cls, instance: Any, dynamic_values: dict[str, Any]) -> ParamView:
        """Build a parameter view from declarative fields and resolved values."""
        dynamic: dict[str, Any] = {}
        static: dict[str, Any] = {}
        specs = collect_param_specs(type(instance))

        if not specs:
            return cls(dict(dynamic_values))

        for spec in specs:
            if spec.kind == "dynamic":
                dynamic[spec.name] = dynamic_values[spec.name]
            else:
                static[spec.name] = getattr(instance, spec.name)
        return cls(dynamic=dynamic, static=static)

    def __getattr__(self, name: str) -> Any:
        try:
            return self.data[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def __getitem__(self, name: str) -> Any:
        """Look up a resolved parameter by name and raise KeyError if it is absent."""
        return self.data[name]

    def __iter__(self):
        """Iterate over the names of resolved parameters."""
        return iter(self.data)

    def __len__(self) -> int:
        return len(self.data)

    def get(self, name: str, default: Any = None) -> Any:
        """Return the resolved parameter value or the supplied default if the name is absent."""
        return self.data.get(name, default)


def _declared_annotations(cls: type[Any]) -> dict[str, Any]:
    """Return a copy of the class's own annotations, including deferred ones."""
    if sys.version_info >= (3, 14):
        from annotationlib import Format, get_annotations

        # Match dataclasses even when a referenced type is not defined yet.
        return get_annotations(cls, format=Format.FORWARDREF)
    return inspect.get_annotations(cls)


def _raw_annotations(cls: type[Any]) -> dict[str, Any]:
    annotations: dict[str, Any] = {}
    for base in reversed(cls.__mro__):
        annotations.update(_declared_annotations(base))
    return annotations


def _is_param_annotation(annotation: Any) -> bool:
    if annotation is Param:
        return True
    if get_origin(annotation) is Param:
        return True
    if isinstance(annotation, str):
        text = annotation if " " not in annotation else annotation.replace(" ", "")
        return text == "Param" or text.startswith("Param[")
    return getattr(annotation, "__origin__", None) is Param


def collect_param_specs(cls: type[Any]) -> tuple[ParamSpec, ...]:
    """Collect declarative calculator field metadata from a dataclass class.

    The cache is per class and read from ``vars(cls)``: reading it with
    ``getattr`` finds a *base* class's cached specs, so a decorated subclass of a
    decorated class silently lost its own parameters.

    Examples
    --------
    >>> from pynbodyext.calculate import collect_param_specs
    >>> from pynbodyext.properties import ParamSum
    >>> assert "parameter" in [s.name for s in collect_param_specs(ParamSum)]
    """
    cached = vars(cls).get("__calculate_param_specs__")
    if cached is not None:
        return cached

    if not is_dataclass(cls):
        return ()

    hints = _raw_annotations(cls)
    specs: list[ParamSpec] = []

    for item in fields(cls):
        raw = item.metadata.get(_PARAM_METADATA_KEY)
        hint = hints.get(item.name)

        if raw is not None:
            specs.append(
                ParamSpec(
                    name=item.name,
                    kind=raw.kind,
                    field_name=raw.field_name,
                    target_units=raw.target_units,
                    optional_units=raw.optional_units,
                    signature=raw.signature,
                )
            )
            continue

        if _is_param_annotation(hint):
            specs.append(ParamSpec(name=item.name, kind="dynamic"))
            continue

        specs.append(ParamSpec(name=item.name, kind="static"))

    result = tuple(specs)
    with contextlib.suppress(Exception):
        type.__setattr__(cls, "__calculate_param_specs__", result)
    return result


def declarative_dynamic_param_specs(cls: type[Any]) -> dict[str, DynamicParamSpec]:
    """Return dynamic resolver specs declared on a dataclass calculator."""
    return {spec.name: spec.as_dynamic_param_spec() for spec in collect_param_specs(cls) if spec.kind == "dynamic"}


def declared_param_field(field: _ParamField) -> _ParamField:
    """Return an independent copy of a declared ``Param`` field.

    ``dataclass`` processing writes ``name``/``type`` onto the ``Field`` it is
    given, so a declaration that is shared by several classes gets a copy per
    class rather than one mutable object.
    """
    spec = field.metadata.get(_PARAM_METADATA_KEY)
    return _make_param_field(
        spec if isinstance(spec, ParamSpec) else ParamSpec(name="", kind="static"),
        field.default,
        init=field.init,
        kw_only=field.kw_only is True,
    )


def collect_base_init_fields(cls: type[Any]) -> dict[str, _ParamField]:
    """Return the constructor params an undecorated role base declares once.

    A role base such as ``TransformBase`` is not itself a dataclass, so a
    ``Param``-declared attribute it defines never reaches the ``__init__`` that
    :func:`~pynbodyext.calculate.nodes.declarative.dataclass_calc` generates
    for a subclass — without help, every subclass has to repeat the declaration
    just to get the parameter (and its type hint).  ``dataclass_calc`` calls this
    to append those declarations as real fields, so a role parameter is written
    once, on the base.

    The walk stops at the first dataclass base: a decorated base already carries
    those declarations as fields, so the subclass inherits them the normal way.
    Nearer bases win a name conflict.
    """
    declared: dict[str, _ParamField] = {}
    for base in cls.__mro__[1:]:
        if is_dataclass(base):
            break
        for name, value in vars(base).items():
            if isinstance(value, _ParamField):
                declared.setdefault(name, value)
    return declared


def declared_annotation(cls: type[Any], name: str) -> Any:
    """Return the annotation *name* was declared with, searching the MRO."""
    for base in cls.__mro__:
        annotations = _declared_annotations(base)
        if name in annotations:
            return annotations[name]
    return Any


def declarative_dependencies(instance: Any) -> list[CalculatorBase[Any, Any]]:
    """Return calculator dependencies nested in declarative dynamic fields."""
    deps: list[CalculatorBase[Any, Any]] = []
    for spec in collect_param_specs(type(instance)):
        if spec.kind == "dynamic":
            deps.extend(dynamic_value_dependencies(getattr(instance, spec.name)))
    return deps
