"""Property adapters that consume one calculator's resolved public value.

Authors override ``process(value)`` and read static configuration from ``self``::

    @PostprocessorBase.dataclass
    class ScaleValues(PostprocessorBase[object]):
        factor: float = 2.0

        def process(self, value):
            return value * self.factor


    scaled = ScaleValues(3.0, source=upstream)

The required keyword-only source is inherited through the existing declarative
field machinery. The ordinary property runtime resolves it inside the same DAG;
the adapter neither starts another run nor converts the source value's units.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from copy import deepcopy
from typing import Any, ClassVar, Generic, TypeVar

from pynbody.snapshot import SimSnap  # noqa: TC002 - public calculate annotation

from pynbodyext.calculate.params.fields import Param, collect_param_specs
from pynbodyext.calculate.result.enums import EffectPolicy

from .base import CalculatorBase
from .pipeline import Pipeline
from .properties import PropertyBase

T = TypeVar("T")


class PostprocessorBase(PropertyBase[T], Generic[T], ABC):
    """Consume one Calculator source via ``process(value)`` and static fields.

    Use ``@PostprocessorBase.dataclass`` on scientific subclasses. ``source`` is
    the only dynamic parameter; raw Result and RecordRef sources are unsupported.
    The adapter owns ``calculate`` so subclasses implement ``process`` only.

    Parameters
    ----------
    name : str, optional
        Display label for the calculator.
    record_policy : RecordPolicy, optional
        Controls what is retained in the execution record.
    default_options : RunOptions, optional
        Default settings for evaluation.

    Returns
    -------
    object
        The concrete process(value) result under .run(sim).value.

    See Also
    --------
    PropertyBase : Use direct particle access if a required field is unavailable.
    Pipeline : Combine a result and its downstream measurement.

    Notes
    -----
    A concrete decorated subclass binds source by keyword. process sees
    only the upstream public value. The conversion below divides a measured
    mass by 10^6 Msol, keeping units explicit at the boundary.

    Examples
    --------
    >>> import pynbody
    >>> sim = pynbody.new(star=3)
    >>> sim["pos"].units, sim["mass"].units = "kpc", "Msol"
    >>> sim["pos"][:, 0] = [0.0, 1.0, 3.0]
    >>> sim["mass"][:] = [1.0, 2.0, 3.0]
    >>> from pynbodyext.calculate import PostprocessorBase
    >>> from pynbodyext.properties import ParamSum
    >>> @PostprocessorBase.dataclass
    ... class MillionSolarMasses(PostprocessorBase[float]):
    ...     def process(self, value):
    ...         return float(value.in_units("Msol")) / 1e6
    >>> assert MillionSolarMasses(source=ParamSum("mass"))(sim) == 6e-6
    """

    # Only a method that opts into named roles expects an exact output mapping.
    required_inputs: ClassVar[tuple[str, ...]] = ()
    _provider_group = "postprocessors"
    source: Param[CalculatorBase[Any, Any]] = Param(kw_only=True)

    def __init_subclass__(cls, **kwargs: Any) -> None:
        # Validate before the base hook registers this class's signature type.
        if cls.calculate is not PostprocessorBase.calculate:
            raise TypeError("PostprocessorBase owns calculate(); override process(value) instead")
        super().__init_subclass__(**kwargs)

    def _init_dataclass_base(self) -> None:
        super()._init_dataclass_base()
        source: Any = self.source
        if not isinstance(source, CalculatorBase):
            raise TypeError("source must be a CalculatorBase; Result and RecordRef are not supported")
        if self.required_inputs:
            if not isinstance(source, Pipeline):
                raise TypeError("named inputs require a Pipeline source")
            self._check_inputs(source.outputs)
        specs = {spec.name: spec for spec in collect_param_specs(type(self))}
        source_spec = specs.get("source")
        if source_spec is None or source_spec.kind != "dynamic" or not source_spec.signature:
            raise TypeError("source must be a signature-bearing dynamic Param")
        if set(self.dynamic_param_names()) != {"source"}:
            raise TypeError("source is the only supported dynamic postprocessor parameter")
        if source_spec.field_name is not None or source_spec.target_units is not None or not source_spec.optional_units:
            raise TypeError("source must pass its value without unit conversion")

    def _check_inputs(self, values: Mapping[str, Any]) -> None:
        if not isinstance(values, Mapping):
            raise TypeError("named inputs require a mapping of outputs")
        required = set(self.required_inputs)
        if required != values.keys():
            missing = sorted(required.difference(values))
            extra = sorted(values.keys() - required)
            raise ValueError(f"{type(self).__name__} input mismatch: missing {missing}, unexpected {extra}")
        for role in self.required_inputs:
            if values[role] is None:
                raise ValueError(f"{type(self).__name__} requires an available {role} input")

    def calculate(self, sim: SimSnap, params: Any = None) -> T:
        """Pass the resolved source value to the scientific authoring hook."""
        if self.required_inputs:
            self._check_inputs(params.source)
        source = deepcopy(params.source) if self.effect == EffectPolicy.MUTATING else params.source
        return self.process(source)

    @abstractmethod
    def process(self, value: Any) -> T:
        """Process the public source value using static configuration on self."""
        raise NotImplementedError
