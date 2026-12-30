"""Probe optional packages and cache native extension import failures."""

import importlib
from functools import lru_cache
from importlib.metadata import version
from importlib.util import find_spec
from typing import Any

__all__ = [
    "GRAVITY_NATIVE_AVAILABLE",
    "NATIVE_MODULE",
    "NativeExtensionWarning",
    "POWERBIN_AVAILABLE",
    "PYNBODY_VERSION",
    "module_available",
    "native_import_error",
    "native_unavailable_reason",
    "require_native_symbol",
]


def module_available(name: str) -> bool:
    """Check whether Python can find a module specification.

    Parameters
    ----------
    name : str
        Import name to resolve in the current environment.

    Returns
    -------
    bool
        True if Python finds a matching module specification.

    See Also
    --------
    native_import_error : Check whether the compiled extension can actually be loaded.

    Notes
    -----
    Discovery does not guarantee a successful import. For a dotted name, resolving the
    parent can import it or raise ModuleNotFoundError. Import-time constants derived from
    this check can become stale if the environment changes.

    Examples
    --------
    >>> from pynbodyext.util.deps import module_available
    >>> assert module_available("math")
    """
    return find_spec(name) is not None


#: The compiled C++ extension: gravity, SPH scatter and measurement kernels.
NATIVE_MODULE = "pynbodyext._native"


class NativeExtensionWarning(UserWarning):
    """Report a missing or unloadable compiled extension as a visible user warning.

    A :class:`UserWarning`, so it is shown by default.  Silence it with
    ``warnings.filterwarnings("ignore", category=NativeExtensionWarning)``.

    Attributes
    ----------
    args : tuple
        Warning message arguments describing the unavailable native backend.

    See Also
    --------
    native_import_error : Inspect the cached import exception.
    native_unavailable_reason : Get the detailed diagnostic text.

    Notes
    -----
    Capture this category locally to diagnose native availability. Suppressing a warning
    does not enable missing kernels or change the algorithm chosen by a caller.

    Examples
    --------
    >>> import warnings
    >>> from pynbodyext.util.deps import NativeExtensionWarning
    >>> with warnings.catch_warnings(record=True) as captured:
    ...     warnings.simplefilter("always", NativeExtensionWarning)
    ...     warnings.warn("example of an unavailable kernel", NativeExtensionWarning)
    >>> assert captured[0].category is NativeExtensionWarning
    """


@lru_cache(maxsize=1)
def native_import_error() -> ImportError | None:
    """Return the cached error from importing the optional native extension.

    Availability means "imports", not "a file exists": a ``_native*.so`` that is
    present but cannot be loaded (wrong architecture, a missing OpenMP runtime,
    an ABI mismatch) counts as unavailable.  The result is cached.

    Returns
    -------
    ImportError or None
        Original import exception on failure, or None after a successful import.

    See Also
    --------
    native_unavailable_reason : Explain an observed failure.
    module_available : Probe module discovery without verifying binary loading.

    Notes
    -----
    A successful import establishes module availability only. Builds can omit
    individual symbols, and kernel execution can still fail independently.

    Examples
    --------
    >>> from pynbodyext.util.deps import GRAVITY_NATIVE_AVAILABLE, native_import_error
    >>> failure = native_import_error()
    >>> assert (failure is None) == GRAVITY_NATIVE_AVAILABLE
    """
    try:
        importlib.import_module(NATIVE_MODULE)
    except ImportError as exc:
        return exc
    return None


def _native_symbol(name: str, default: Any = None) -> Any:
    """Look up a kernel or capability on demand, using a default for unavailable symbols."""
    try:
        from pynbodyext import _native
    except ImportError:
        return default
    return getattr(_native, name, default)


def require_native_symbol(name: str) -> Any:
    """Resolve a required compiled kernel or report why it is unavailable.

    Parameters
    ----------
    name : str
        Symbol or class method expected in this build of the compiled extension.

    Returns
    -------
    object
        The named binding, without calling it.

    Raises
    ------
    ImportError
        The extension could not be loaded or this build lacks the symbol.

    See Also
    --------
    native_import_error : Inspect the original load failure.

    Notes
    -----
    Look up the binding when selecting an algorithm. A previously installed
    build can support older calls while lacking a newer kernel. Exceptions
    raised inside the selected kernel reach its caller unchanged.

    Examples
    --------
    >>> from pynbodyext.util.deps import GRAVITY_NATIVE_AVAILABLE, require_native_symbol
    >>> if GRAVITY_NATIVE_AVAILABLE:
    ...     assert callable(require_native_symbol("Octree"))
    """
    root, _, member = name.partition(".")
    symbol = _native_symbol(root)
    if member:
        symbol = getattr(symbol, member, None)
    if symbol is not None:
        return symbol
    failure = native_import_error()
    if failure is not None:
        raise ImportError(native_unavailable_reason(), name=NATIVE_MODULE) from failure
    raise ImportError(
        f"{NATIVE_MODULE} lacks {name!r}. Rebuild the extension or reinstall the matching package.", name=NATIVE_MODULE
    )


def native_unavailable_reason() -> str:
    """Describe a reported native-extension failure and suggest build checks.

    Returns
    -------
    str
        Diagnostic naming the compiled module and, on a known failure, the cause and rebuild
        advice.

    See Also
    --------
    native_import_error : Determine whether an import failed before requesting the message.

    Notes
    -----
    A missing module and an unloadable binary require different checks. When the cached
    import succeeded this helper still returns a generic message. Use the import error
    itself as the availability test.

    Examples
    --------
    >>> from pynbodyext.util.deps import NATIVE_MODULE, native_unavailable_reason
    >>> assert NATIVE_MODULE in native_unavailable_reason()
    """
    exc = native_import_error()
    rebuild = (
        "Rebuild it with `python setup.py build_ext --inplace` (or reinstall pynbodyext) "
        "and check the build output; see the README for compiler requirements."
    )
    if exc is None:
        return f"{NATIVE_MODULE} is reported unavailable."
    if isinstance(exc, ModuleNotFoundError) and exc.name == NATIVE_MODULE:
        return f"{NATIVE_MODULE} is not built. {rebuild}"
    return f"{NATIVE_MODULE} is present but failed to load ({type(exc).__name__}: {exc}). {rebuild}"


GRAVITY_NATIVE_AVAILABLE: bool = native_import_error() is None

# Adaptive image binning (`pynbodyext.imaging.image.adaptive`).
POWERBIN_AVAILABLE: bool = module_available("powerbin")


PYNBODY_VERSION = version("pynbody")
