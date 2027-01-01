"""The built-in binning algorithms: where a mode turns into bin edges.

A mode name ("linear", "log", "equaln") maps to a function of the sampled values
and the requested range; ``register_bin_algorithm`` adds one, and ``BIN_ALGORITHMS``
is the table both the bin nodes and the extension hooks read.  Kept apart from
``axes.py`` so that "add a binning mode" has one small file to open, and so the
axis object itself stays about geometry rather than construction.

The algorithms return *edges*, or any ``ArrayLike`` the caller accepts, and take
``(values, nbins, vmin, vmax)``; they never look at a ``BinAxis``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, overload

import numpy as np

from pynbodyext import _assembly
from pynbodyext.kernels.intervals import assign_intervals

ArrayLike = Any
BinAlgorithm = Callable[[np.ndarray, int, float, float], ArrayLike]


def _as_1d_array(value: Any, *, name: str) -> np.ndarray:
    arr = np.asarray(value)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional.")
    return arr


def _linear_edges(values: np.ndarray, nbins: int, vmin: float, vmax: float) -> np.ndarray:
    return np.linspace(vmin, vmax, nbins + 1)


def _log_edges(values: np.ndarray, nbins: int, vmin: float, vmax: float) -> np.ndarray:
    if vmin <= 0 or vmax <= 0:
        raise ValueError("log bin mode requires positive vmin and vmax.")
    edges = np.logspace(np.log10(vmin), np.log10(vmax), nbins + 1)
    edges[0], edges[-1] = vmin, vmax
    return edges


def _equaln_edges(
    values: np.ndarray, nbins: int, vmin: float, vmax: float, *, include_rightmost: bool = True
) -> np.ndarray:
    _, inside = assign_intervals(
        np.asarray(values), np.array([vmin]), np.array([vmax]), include_rightmost=include_rightmost
    )
    finite = np.asarray(values)[inside]
    if finite.size == 0:
        raise ValueError("equaln bin mode requires at least one finite value in range.")
    quantiles = np.linspace(0.0, 1.0, nbins + 1)
    edges = np.quantile(finite, quantiles)
    edges[0] = vmin
    edges[-1] = vmax
    return edges


BIN_ALGORITHMS: dict[str, BinAlgorithm] = {
    "linear": _linear_edges,
    "lin": _linear_edges,
    "log": _log_edges,
    "equaln": _equaln_edges,
    "quantile": _equaln_edges,
}


@overload
def register_bin_algorithm(
    name: str, func: None = None, *, overwrite: bool = False
) -> Callable[[BinAlgorithm], BinAlgorithm]: ...


@overload
def register_bin_algorithm(name: str, func: BinAlgorithm, *, overwrite: bool = False) -> BinAlgorithm: ...


def register_bin_algorithm(
    name: str, func: BinAlgorithm | None = None, *, overwrite: bool = False
) -> BinAlgorithm | Callable[[BinAlgorithm], BinAlgorithm]:
    """Register an edge generator for a named Bin1D mode.

    Parameters
    ----------
    name : str
        Mode name added to the process-wide BIN_ALGORITHMS mapping.
    func : callable, optional
        Function of values, nbins, vmin and vmax. Omit for decorator syntax.
    overwrite : bool, default False
        Allow replacement of an existing algorithm. A duplicate otherwise raises
        KeyError.

    Returns
    -------
    callable
        The registered function when supplied directly, otherwise its decorator.

    See Also
    --------
    Bin1D : Use the new mode to materialize intervals.

    Notes
    -----
    Return nbins + 1 strictly increasing boundaries in the field units. Register
    the same algorithm before reconstructing a saved plan in another process. In
    the example a linear spacing in squared radius gives equal-area circular
    annuli for nonnegative radii.

    Examples
    --------
    Install a new mode in a fresh process and check the annular areas.

    >>> import numpy as np
    >>> from pynbodyext.calculate.bins import register_bin_algorithm
    >>> @register_bin_algorithm("example_equal_area")
    ... def equal_area(values, nbins, vmin, vmax):
    ...     return np.sqrt(np.linspace(vmin**2, vmax**2, nbins + 1))
    >>> edges = equal_area(np.array([0.5, 1.5]), 2, 0, 2)
    >>> np.testing.assert_allclose(np.diff(edges**2), [2, 2])
    """

    def decorator(algorithm: BinAlgorithm) -> BinAlgorithm:
        _assembly.require_explicit_registration("bin algorithms")
        if not overwrite and name in BIN_ALGORITHMS:
            raise KeyError(f"Bin algorithm {name!r} is already registered.")
        BIN_ALGORITHMS[name] = algorithm
        return algorithm

    if func is None:
        return decorator
    return decorator(func)
