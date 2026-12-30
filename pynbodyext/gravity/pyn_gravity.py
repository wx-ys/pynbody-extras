"""Adapt snapshot fields, target coordinates and softening lengths to the gravity solver."""

from typing import Any

import numpy as np
from numpy.typing import NDArray
from pynbody import units
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap

from pynbodyext.util.arrays import scaled_values

from ._solver import GravityResult, MeshRefinement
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


def calculate_gravity(
    sim: SimSnap,
    positions: NDArray[np.float64] | SimArray | None = None,
    softening: NDArray[np.float64] | SimArray | float | None = None,
    method: str = "tree",
    threads: int = 0,
    *,
    kernel: KernelKind = KernelKind.No,
    quantities: tuple[str, ...] | str = ("potential", "acceleration"),
    source_indices: Any = None,
    target_softening: Any = None,
    **kwargs: Any,
) -> GravityResult:
    """Evaluate gravity in physical units for a snapshot and optional target positions.

    Parameters
    ----------
    sim : SimSnap
        Sources with positions and masses. Supply any cosmological conversion
        context on this snapshot.
    positions : array-like, optional
        External coordinates (M, 3). Omit to evaluate the source particles.
    softening : float or array-like, optional
        Common or per-source lengths. Select the matching kernel explicitly.
    method : str, optional
        Numerical solver. The default is the isolated tree.
    threads : int, optional
        Native workers for this call. Zero inherits the runtime setting.
    kernel : KernelKind, optional
        Softening law. Spline lengths denote the full support radius.
    quantities : str or tuple of str, optional
        Select potential, acceleration and optionally tidal.
    source_indices : integer array, optional
        Source row to exclude per explicit target. Use -1 for an external point.
    target_softening : array-like, optional
        Length per explicit target. The larger length in each pair applies.
    **kwargs
        Gravity.prepare settings. Bare lengths use the source position unit.
        For FMM, rtol is dimensionless. Supply atol as an acceleration
        SimArray or in G times source mass unit per squared position unit.

    Returns
    -------
    GravityResult
        Potential in km²/s², acceleration in km/s² and acceleration Jacobian
        in s⁻². Unrequested fields are None. Diagnostics use source units.

    Notes
    -----
    The snapshot supplies the scale factor and Hubble parameter needed to
    convert comoving lengths. No Hubble flow or expansion term is added.

    Examples
    --------
    >>> import pynbody
    >>> from pynbodyext.gravity import calculate_gravity
    >>> sim = pynbody.new(dm=1)
    >>> sim["pos"].units, sim["mass"].units = "kpc", "Msol"
    >>> sim["mass"][:] = 1e9
    >>> result = calculate_gravity(sim, [[1.0, 0.0, 0.0]], method="direct")
    >>> assert result.acceleration[0, 0] < 0
    """
    tree = {key: kwargs.pop(key) for key in ("leaf_capacity", "multipole_order") if key in kwargs}
    gravity, points = _prepare_gravity(sim, positions, softening, kernel, tree)
    for key in ("box_size", "split_scale", "origin", "cutoff"):
        if isinstance(kwargs.get(key), SimArray):
            kwargs[key] = _coerce_softening(sim, kwargs[key])
    patch = kwargs.get("refinement")
    if isinstance(patch, MeshRefinement):
        centre = patch.centre
        width = patch.width
        if isinstance(centre, SimArray):
            centre = _source_lengths(centre, sim)
        if isinstance(width, SimArray):
            if width.ndim != 0:
                raise ValueError("refinement width must be a scalar length.")
            width = float(_source_lengths(width, sim))
        kwargs["refinement"] = MeshRefinement(centre, width, patch.mesh)
    if isinstance(kwargs.get("atol"), SimArray):
        acceleration = units.G * sim["mass"].units / sim["pos"].units ** 2
        value = kwargs["atol"]
        if value.ndim != 0:
            raise ValueError("atol must be a scalar acceleration.")
        context = {**value.conversion_context(), **sim.conversion_context()}
        kwargs["atol"] = float(value) * value.units.ratio(acceleration, **context)
    result = gravity.solve(
        points,
        method=method,
        threads=threads,
        quantities=quantities,
        source_indices=source_indices,
        target_softening=_coerce_softening(sim, target_softening),
        **kwargs,
    )

    def physical(values: np.ndarray | None, power: int, unit: str) -> SimArray | None:
        if values is None:
            return None
        arr = SimArray(values, units.G * sim["mass"].units / sim["pos"].units ** power, copy=False)
        arr.sim = sim
        arr.convert_units(unit)
        return arr

    return GravityResult(
        physical(result.potential, 1, "km**2 s**-2"),
        physical(result.acceleration, 2, "km s**-2"),
        physical(result.tidal, 3, "s**-2"),
        result.diagnostics,
    )


def calculate_potential(
    sim: SimSnap,
    positions: NDArray[np.float64] | SimArray | None = None,
    softening: NDArray[np.float64] | SimArray | float | None = None,
    method: str = "tree",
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
    method : {"direct", "tree", "fmm", "ewald", "tree_ewald", "fmm_ewald", "pm", "p3m", "treepm", "fmmpm"}, optional
        Supply box_size for Ewald or a mesh. Periodic methods solve for
        density minus its mean. Select boundary="isolated" for padded PM.
    threads : int, optional
        Number of threads (0 uses all available).
    kernel : KernelKind, optional
        Softening kernel kind used by the backend (default: Newtonian).

    Other Parameters
    ----------------
    theta : float, optional
        Finite nonnegative opening angle, capped at one (hierarchical methods).
    leaf_capacity : int, optional
        Octree leaf capacity (hierarchical methods).
    multipole_order : int, optional
        Multipole expansion order (hierarchical methods).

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
    >>> sim["pos"][:, 0] = [-1.0, 1.0]
    >>> sim["mass"][:] = 1e7
    >>> target = np.array([[3.0, 0.0, 0.0]])
    >>> pot = calculate_potential(sim, positions=target, method="direct", threads=1)
    >>> tree = calculate_potential(sim, positions=target, method="tree", theta=0.6, threads=1)
    >>> assert float(pot.flat[0]) < 0
    >>> np.testing.assert_allclose(tree, pot, rtol=1e-6)
    >>> soft = calculate_potential(
    ...     sim, positions=target, softening=0.02, kernel=KernelKind.Plummer, method="tree", threads=1
    ... )
    >>> assert np.isfinite(soft).all()
    """
    return calculate_gravity(
        sim, positions, softening, method, threads, kernel=kernel, quantities="potential", **kwargs
    ).potential


def calculate_acceleration(
    sim: SimSnap,
    positions: NDArray[np.float64] | SimArray | None = None,
    softening: NDArray[np.float64] | SimArray | float | None = None,
    method: str = "tree",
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
    method : {"direct", "tree", "fmm", "ewald", "tree_ewald", "fmm_ewald", "pm", "p3m", "treepm", "fmmpm"}, optional
        Supply box_size for Ewald or a mesh. Periodic methods solve for
        density minus its mean. Select boundary="isolated" for padded PM.
    threads : int, optional
        Number of threads (0 uses all available).
    kernel : KernelKind, optional
        Softening kernel kind used by the backend (default: Newtonian).

    Other Parameters
    ----------------
    theta : float, optional
        Finite nonnegative opening angle, capped at one (hierarchical methods).
    leaf_capacity : int, optional
        Octree leaf capacity (hierarchical methods).
    multipole_order : int, optional
        Multipole expansion order (hierarchical methods).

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
    >>> sim["pos"][:, 0] = [-1.0, 1.0]
    >>> sim["mass"][:] = 1e7
    >>> target = np.array([[3.0, 0.0, 0.0]])
    >>> acc = calculate_acceleration(sim, positions=target, method="direct", threads=1)
    >>> tree = calculate_acceleration(sim, positions=target, method="tree", theta=0.6, threads=1)
    >>> assert float(acc.flat[0]) < 0
    >>> np.testing.assert_allclose(tree, acc, rtol=1e-6)
    >>> soft = calculate_acceleration(
    ...     sim, positions=target, softening=0.02, kernel=KernelKind.Spline, method="tree", threads=1
    ... )
    >>> assert np.isfinite(soft).all()
    """
    return calculate_gravity(
        sim, positions, softening, method, threads, kernel=kernel, quantities="acceleration", **kwargs
    ).acceleration
