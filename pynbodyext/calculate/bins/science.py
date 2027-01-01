"""Factory namespace shared by bin plans and measured grids.

A provider publishes each query constructor with @query_factory. The
namespace activates the bin family on the first factory lookup or listing.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from contextlib import contextmanager
from keyword import iskeyword
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, TypeVar

from pynbodyext import _assembly

if TYPE_CHECKING:
    from collections.abc import Iterator

_Factory = TypeVar("_Factory", bound=Callable[..., Any])
_FACTORIES: dict[str, Callable[..., Any]] = {}


def query_factory(function: _Factory) -> _Factory:
    """Expose a named constructor on both the planned and measured query views.

    Parameters
    ----------
    function : callable
        Public, named function constructing one query or a group of queries.

    Returns
    -------
    callable
        The unchanged function with its original signature and documentation.

    See Also
    --------
    derived : Register the versioned measurement requested by a constructor.

    Notes
    -----
    A factory assembles requests only. The selected columns own their versions,
    settings and required particle fields. View methods and previously registered
    factory names cannot be shadowed. Place new providers in
    pynbodyext.extensions.bin_derived for automatic discovery.

    Examples
    --------
    >>> from pynbodyext.calculate import Bin1D, query_factory
    >>> @query_factory
    ... def example_mass_fields():
    ...     return ("mass.sum", "count")
    >>> assert Bin1D("x", nbins=1).queries.example_mass_fields() == ("mass.sum", "count")
    """
    name = getattr(function, "__name__", "")
    if (
        not callable(function)
        or not isinstance(name, str)
        or not name.isidentifier()
        or name.startswith("_")
        or iskeyword(name)
    ):
        raise ValueError("A query factory requires a public identifier.")
    # A direct user registration must see names owned by the installed providers.
    # During a provider import its register() hook may still be undefined.
    module = getattr(function, "__module__", "") or ""
    _assembly.check_source(module, "bin_derived")
    factories = (
        _assembly.declarations(_FACTORIES) if module.startswith("pynbodyext.extensions.bin_derived.") else _factories()
    )
    if factories.get(name) is function:
        return function
    if name not in factories and any(
        name in vars(cls) for cls in (type, ScienceQueries, *ScienceQueries.__subclasses__())
    ):
        raise ValueError(f"Query factory {name!r} conflicts with a query view method.")
    if factories.setdefault(name, function) is not function:
        raise ValueError(f"Query factory {name!r} is already registered.")
    if ScienceQueries._published:
        setattr(ScienceQueries, name, staticmethod(function))
    return function


def _factories() -> dict[str, Callable[..., Any]]:
    _assembly.ensure("bin_derived")
    return _FACTORIES


def query_factories() -> Mapping[str, Callable[..., Any]]:
    """Return a read-only snapshot of the committed bin query constructors.

    Returns
    -------
    Mapping
        Public names mapped to the original functions shared by plans and results.

    Notes
    -----
    The first call activates the bin providers. A later registration appears
    only in subsequent snapshots. Taking a snapshot never evaluates a query.

    Examples
    --------
    >>> from pynbodyext.calculate import Bin1D
    >>> from pynbodyext.calculate.bins.science import query_factories
    >>> assert query_factories()["fourier"] is Bin1D("rxy", nbins=1).queries.fourier
    """
    return MappingProxyType(_factories().copy())


def _lookup(name: str) -> Callable[..., Any]:
    if not name.startswith("_"):
        factory = _factories().get(name)
        if factory is not None:
            return factory
    raise AttributeError(name)


class _FactoryMeta(type):
    """Expose dynamically discovered constructors to class-level introspection."""

    def __dir__(cls) -> list[str]:
        return sorted(set(super().__dir__()) | _factories().keys())

    if not TYPE_CHECKING:

        def __getattr__(cls, name: str) -> Callable[..., Any]:
            return _lookup(name)


class ScienceQueries(metaclass=_FactoryMeta):
    """Provide the same scientific query factories before and after measurement."""

    _published = False

    def __dir__(self) -> list[str]:
        return sorted(set(super().__dir__()) | _factories().keys())

    if TYPE_CHECKING:
        # BEGIN shortcuts from scripts/refresh_query_types.py
        from pynbodyext.extensions.bin_derived import (
            deposition as _deposition,
            extrema as _extrema,
            formation as _formation,
            freefall as _freefall,
            gas_maps as _gas_maps,
            halo as _halo,
            jeans as _jeans,
            kinematics as _kinematics,
            lensing as _lensing,
            photometry as _photometry,
            radial as _radial,
            spectroscopy as _spectroscopy,
            stellar as _stellar,
        )

        abundance = staticmethod(_stellar.abundance)
        cgm = staticmethod(_halo.cgm)
        column_density = staticmethod(_gas_maps.column_density)
        deposit = staticmethod(_deposition.deposit)
        equilibrium = staticmethod(_halo.equilibrium)
        extrema = staticmethod(_extrema.extrema)
        fourier = staticmethod(_radial.fourier)
        free_fall = staticmethod(_freefall.free_fall)
        gas_projection = staticmethod(_gas_maps.gas_projection)
        jeans = staticmethod(_jeans.jeans)
        kinematics = staticmethod(_kinematics.kinematics)
        lensing = staticmethod(_lensing.lensing)
        photometry = staticmethod(_photometry.photometry)
        rotation_curve = staticmethod(_radial.rotation_curve)
        spectroscopy = staticmethod(_spectroscopy.spectroscopy)
        spin = staticmethod(_stellar.spin)
        star_formation = staticmethod(_formation.star_formation)
        # END generated shortcuts

    else:

        def __getattr__(self, name: str) -> Callable[..., Any]:
            return _lookup(name)


@contextmanager
def _publish_factories() -> Iterator[None]:
    """Keep shortcuts only if the host commits all of its other declarations."""
    factories = _assembly.declarations(_FACTORIES)
    was_published = ScienceQueries._published
    previous = {name: vars(ScienceQueries)[name] for name in factories if name in vars(ScienceQueries)}
    try:
        for name, function in factories.items():
            setattr(ScienceQueries, name, staticmethod(function))
        ScienceQueries._published = True
        yield
    except BaseException:
        ScienceQueries._published = was_published
        for name in factories:
            if name in previous:
                setattr(ScienceQueries, name, previous[name])
            elif name in vars(ScienceQueries):
                delattr(ScienceQueries, name)
        raise


_assembly.bind_factories(_publish_factories)
