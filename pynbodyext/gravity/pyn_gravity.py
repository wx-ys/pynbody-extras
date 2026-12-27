"""Adapt snapshot fields, target coordinates and softening lengths to the gravity solver."""

from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from pynbody import units
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap

from pynbodyext.util.arrays import scaled_values

from .base import Gravity, KernelKind, TreeOptions


def _source_lengths(values: SimArray, sim: SimSnap) -> np.ndarray:
    """Pass native units through and promote before rescaling close target coordinates."""
    unit = sim["pos"].units
    context = {**values.conversion_context(), **sim.conversion_context()}
    return scaled_values(np.asarray(values), values.units.ratio(unit, **context))


def _coerce_softening(
    sim: SimSnap, softening: NDArray[np.float64] | SimArray | float | None
) -> NDArray[np.float64] | float | None:
    if softening is None:
        return None
    if isinstance(softening, SimArray):
        # Convert to same length units as positions, then drop units for C++ backend.
        arr = _source_lengths(softening, sim)
        if arr.ndim == 0:
            return float(arr)
        return arr
    if isinstance(softening, (float, int, np.floating, np.integer)):
        return float(softening)
    return np.asarray(softening)


def _prepare_gravity(
    sim: SimSnap,
    positions: NDArray[np.float64] | SimArray | None,
    softening: NDArray[np.float64] | SimArray | float | None,
    kernel: KernelKind,
    options: dict[str, Any],
) -> tuple[Gravity, NDArray[np.float64] | SimArray | None]:
    """Build the solver and express all lengths in the source snapshot's position units."""
    unknown = options.keys() - {"theta", "leaf_capacity", "multipole_order"}
    if unknown:
        raise TypeError(f"Unknown gravity options: {', '.join(sorted(unknown))}")
    soft = _coerce_softening(sim, softening)
    solver = Gravity(
        sim["pos"],
        sim["mass"],
        softening=soft,
        _borrow=True,
        kernel=kernel,
        leaf_capacity=options.get("leaf_capacity", TreeOptions.leaf_capacity),
        multipole_order=options.get("multipole_order", TreeOptions.multipole_order),
    )
    if isinstance(positions, SimArray):
        positions = _source_lengths(positions, sim)
    return solver, positions


def calculate_potential(
    sim: SimSnap,
    positions: NDArray[np.float64] | SimArray | None = None,
    softening: NDArray[np.float64] | SimArray | float | None = None,
    method: Literal["direct", "tree"] = "tree",
    threads: int = 0,
    *,
    kernel: KernelKind = KernelKind.No,
    **kwargs: Any,
) -> SimArray:
    """Compute gravitational potentials for a pynbody snapshot.

    Parameters
    ----------
    sim : SimSnap
        Simulation snapshot containing ``pos`` and ``mass``.
    positions : NDArray[np.float64] | SimArray | None, optional
        Target positions (M, 3). If None, computes at particle positions.
        If a SimArray is provided, it is converted to ``sim["pos"].units``.
    softening : float | array (N,) | SimArray | None, optional
        Softening length(s). Scalars apply a uniform softening; arrays are
        per-particle softenings. If a SimArray is provided, it is converted
        to ``sim["pos"].units`` before passing to the backend.
    method : {"direct", "tree"}, optional
        Evaluation method.
    threads : int, optional
        Number of threads (0 uses all available).
    kernel : KernelKind, optional
        Softening kernel kind used by the backend (default: Newtonian).

    Other Parameters
    ----------------
    theta : float, optional
        Finite nonnegative opening angle, capped at one (tree method only).
    leaf_capacity : int, optional
        Octree leaf capacity (tree method only).
    multipole_order : int, optional
        Multipole expansion order (tree method only).

    Returns
    -------
    SimArray
        Potentials with units of ``G * mass / length`` (returned in ``km^2 s^-2``).

    See Also
    --------
    calculate_acceleration : Evaluate the other gravitational observable for the same sources.
    Gravity : Reuse a solver when querying many target sets.

    Notes
    -----
    For unsoftened sources, Phi(x) = -G sum_i m_i/|x_i-x|.
    This expression assumes distinct source and target positions. Specify
    a kernel and compatible softening when modelling finite sources.
    Tree grouping is approximate. Compare against direct summation with
    the same kernel, inputs and units before adjusting the opening angle.

    Examples
    --------
    With the native gravity extension, compare both methods away from the sources.

    >>> import numpy as np
    >>> import pynbody
    >>> from pynbodyext.gravity import calculate_potential, KernelKind
    >>> sim = pynbody.new(dm=2)
    >>> sim["pos"].units, sim["mass"].units = "kpc", "Msol"
    >>> sim["pos"][:, 0] = [-1., 1.]
    >>> sim["mass"][:] = 1e7
    >>> target = np.array([[3., 0., 0.]])
    >>> pot = calculate_potential(sim, positions=target, method="direct", threads=1)
    >>> tree = calculate_potential(sim, positions=target, method="tree", theta=0.6, threads=1)
    >>> assert float(pot.flat[0]) < 0
    >>> np.testing.assert_allclose(tree, pot, rtol=1e-6)
    >>> soft = calculate_potential(sim, positions=target, softening=0.02,
    ...     kernel=KernelKind.Plummer, method="tree", threads=1)
    >>> assert np.isfinite(soft).all()
    """
    grav_helper, positions = _prepare_gravity(sim, positions, softening, kernel, kwargs)

    if method == "direct":
        pot = grav_helper.direct_potentials(positions, threads)
    elif method == "tree":
        theta = kwargs.get("theta", 0.7)
        pot = grav_helper.tree_potentials(positions, theta, threads)
    else:
        raise ValueError(f"Unknown method: {method}")

    res = SimArray(pot, units.G * sim["mass"].units / sim["pos"].units, copy=False)
    res.sim = sim
    res.convert_units("km**2 s**-2")
    return res


def calculate_acceleration(
    sim: SimSnap,
    positions: NDArray[np.float64] | SimArray | None = None,
    softening: NDArray[np.float64] | SimArray | float | None = None,
    method: Literal["direct", "tree"] = "tree",
    threads: int = 0,
    *,
    kernel: KernelKind = KernelKind.No,
    **kwargs: Any,
) -> SimArray:
    """Compute gravitational accelerations for a pynbody snapshot.

    Parameters
    ----------
    sim : SimSnap
        Simulation snapshot containing ``pos`` and ``mass``.
    positions : NDArray[np.float64] | SimArray | None, optional
        Target positions (M, 3). If None, computes at particle positions.
        If a SimArray is provided, it is converted to ``sim["pos"].units``.
    softening : float | array (N,) | SimArray | None, optional
        Softening length(s). Scalars apply a uniform softening; arrays are
        per-particle softenings. If a SimArray is provided, it is converted
        to ``sim["pos"].units`` before passing to the backend.
    method : {"direct", "tree"}, optional
        Evaluation method.
    threads : int, optional
        Number of threads (0 uses all available).
    kernel : KernelKind, optional
        Softening kernel kind used by the backend (default: Newtonian).

    Other Parameters
    ----------------
    theta : float, optional
        Finite nonnegative opening angle, capped at one (tree method only).
    leaf_capacity : int, optional
        Octree leaf capacity (tree method only).
    multipole_order : int, optional
        Multipole expansion order (tree method only).

    Returns
    -------
    SimArray
        Accelerations with units of ``G * mass / length^2`` (returned in ``km s^-2``).

    See Also
    --------
    calculate_potential : Evaluate the other gravitational observable for the same sources.
    Gravity : Reuse a solver when querying many target sets.

    Notes
    -----
    For unsoftened sources, a(x) = G sum_i m_i (x_i-x)/|x_i-x|³.
    This expression assumes distinct source and target positions. Specify
    a kernel and compatible softening when modelling finite sources.
    Tree grouping is approximate. Compare against direct summation with
    the same kernel, inputs and units before adjusting the opening angle.

    Examples
    --------
    With the native gravity extension, compare both methods away from the sources.

    >>> import numpy as np
    >>> import pynbody
    >>> from pynbodyext.gravity import calculate_acceleration, KernelKind
    >>> sim = pynbody.new(dm=2)
    >>> sim["pos"].units, sim["mass"].units = "kpc", "Msol"
    >>> sim["pos"][:, 0] = [-1., 1.]
    >>> sim["mass"][:] = 1e7
    >>> target = np.array([[3., 0., 0.]])
    >>> acc = calculate_acceleration(sim, positions=target, method="direct", threads=1)
    >>> tree = calculate_acceleration(sim, positions=target, method="tree", theta=0.6, threads=1)
    >>> assert float(acc.flat[0]) < 0
    >>> np.testing.assert_allclose(tree, acc, rtol=1e-6)
    >>> soft = calculate_acceleration(sim, positions=target, softening=0.02,
    ...     kernel=KernelKind.Spline, method="tree", threads=1)
    >>> assert np.isfinite(soft).all()
    """
    grav_helper, positions = _prepare_gravity(sim, positions, softening, kernel, kwargs)

    if method == "direct":
        acc = grav_helper.direct_accelerations(positions, threads)
    elif method == "tree":
        theta = kwargs.get("theta", 0.7)
        acc = grav_helper.tree_accelerations(positions, theta, threads)
    else:
        raise ValueError(f"Unknown method: {method}")

    res = SimArray(acc, units.G * sim["mass"].units / sim["pos"].units ** 2, copy=False)
    res.sim = sim
    res.convert_units("km s**-2")
    return res
