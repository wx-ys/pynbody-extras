"""Registration and numerical protocol shared by built-in and user statistics."""

from __future__ import annotations

import warnings
import weakref
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np

    from .registries import DerivedRegistry


# Only registries with legacy dotted keys need to preflight a grammar change.
# Subscriptions are process-local and must not enter a serialized registry.
DOTTED_REGISTRIES: weakref.WeakSet[DerivedRegistry] = weakref.WeakSet()


class StatRegistry:
    """Registry of registered :class:`BinStatisticBase` subclasses."""

    def __init__(self, classes: list[type[BinStatisticBase]] | None = None) -> None:
        self._classes = classes if classes is not None else []

    def register(self, cls: type[BinStatisticBase]) -> None:
        if cls in self._classes:
            return
        if cls.example_name and self.get(cls.example_name) is not None:
            raise KeyError(f"Statistic {cls.example_name!r} is already registered.")
        for token in ("density", *self.keys()):
            if cls.valid(token) is not None:
                raise ValueError(f"Statistic matcher conflicts with the reserved token {token!r}.")
        for registry in DOTTED_REGISTRIES:
            if registry._pipeline._stats is self:
                registry._check_pipeline(stats=StatRegistry([cls]))
        self._classes.append(cls)

    def get(self, key: str) -> BinStatisticBase | None:
        match = None
        for cls in self._classes:
            inst = cls.valid(key)
            if inst is not None:
                if match is not None:
                    raise ValueError(f"Ambiguous statistic {key!r}.")
                match = inst
        return match

    def keys(self) -> list[str]:
        return [cls.example_name for cls in self._classes if cls.example_name is not None]


STAT_REGISTRY = StatRegistry()


class BinStatisticBase:
    """Define the numerical reduction and token matching protocol for a bin statistic.

    Parameters
    ----------
    key : str
        Terminal query token identifying an instance of the concrete statistic.

    Returns
    -------
    BinStatisticBase
        A subclass instance consumes a values array and optional weights. Its
        scalar result is used for each bin when no vectorized implementation is
        supplied.

    See Also
    --------
    statistic : Register a function without implementing the subclass protocol.

    Notes
    -----
    Subclass and implement ``__call__``.  Override ``valid`` to control which
    string key(s) this statistic matches.  Set ``example_name`` to a
    representative key string (used for autocomplete). Registration probes
    ``valid`` before Python binds the new class name, so use ``cls`` there.

    Subclasses auto-register in ``STAT_REGISTRY`` via ``__init_subclass__``.
    Pass ``abstract=True`` to declare an intermediate base class that should
    *not* be registered::

        class MyWeightedBase(BinStatisticBase, abstract=True): ...

    Set a positive integer version on reusable implementations and load their
    definitions before replay. Override output_units if the result changes
    dimensions. Guard empty samples and validate support for weights explicitly.

    Examples
    --------
    Register an unweighted range in a fresh process.

    >>> import numpy as np
    >>> from pynbodyext.calculate.bins.statistics import BinStatisticBase, get_statistic
    >>> class ExampleRange(BinStatisticBase):
    ...     example_name = "example_range"
    ...     version = 1
    ...
    ...     def __call__(self, arr, weight):
    ...         if weight is not None:
    ...             raise ValueError("An unweighted sample is required")
    ...         return float(np.ptp(arr)) if len(arr) else np.nan
    >>> reduce_range = get_statistic("example_range")
    >>> assert reduce_range(np.array([3.0, 1.0, 8.0]), None) == 7
    """

    example_name: str | None = None
    version: Any = None
    sph_batch: Any = None

    def validate_weight(self, weighted: bool) -> None:
        """Raise before reduction when the query supplies unsupported weights."""

    def output_units(self, units: Any, weight_units: Any) -> Any:
        """Preserve the field units by default, regardless of the weight units."""
        return units

    def __init_subclass__(cls, abstract: bool = False, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if abstract:
            return
        if getattr(cls, "example_name", None) is None:
            warnings.warn(
                f"BinStatisticBase subclass {cls.__name__!r} is missing example_name; "
                "add one for completions to work correctly.",
                stacklevel=2,
            )
        if "version" not in vars(cls):
            cls.version = 0 if cls.__module__ == __package__ + ".builtins.reductions" else object()
        elif type(cls.version) is not int or cls.version < 1:
            raise ValueError("Statistic version must be a positive integer.")
        # A renamed subclass is a new statistic. A parent's matcher can
        # otherwise still claim its original token and make both unusable.
        if "example_name" in vars(cls) and "valid" not in vars(cls):
            cls.valid = vars(BinStatisticBase)["valid"]  # type: ignore[method-assign]
        # A different scalar formula needs its own batch implementation.
        if "__call__" in vars(cls) and "vectorized_call" not in vars(cls):
            cls.vectorized_call = BinStatisticBase.vectorized_call  # type: ignore[method-assign]
        STAT_REGISTRY.register(cls)

    def __init__(self, key: str) -> None:
        self.key = key

    def __call__(self, arr: np.ndarray, weight: np.ndarray | None) -> float:
        """Reduce one bin's values and optional weights to a scalar in a concrete statistic."""
        raise NotImplementedError

    def vectorized_call(
        self, values: np.ndarray, bins: np.ndarray, weights: np.ndarray | None, nbins: int
    ) -> np.ndarray | None:
        """Compute statistic over all bins simultaneously without a Python loop.

        Parameters
        ----------
        values:
            Float array for valid (assigned) particles only, with any pipeline
            transforms already applied.  Shape ``(n_valid,)``.
        bins:
            Flat bin index for each valid particle.  All values are ``>= 0``.
            Shape ``(n_valid,)``.
        weights:
            Weight array for valid particles, or ``None``.  Shape ``(n_valid,)``.
        nbins:
            Total number of bins.

        Returns
        -------
        np.ndarray or None
            1-D float array of length ``nbins`` (``np.nan`` for empty bins),
            or ``None`` to fall back to the per-bin Python loop.
        """
        return None

    @classmethod
    def valid(cls, key: str) -> BinStatisticBase | None:
        """Return an instance if *key* matches this statistic, else ``None``."""
        if cls.example_name is not None and key == cls.example_name:
            return cls(key)
        return None
