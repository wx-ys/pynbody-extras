"""Adapt snapshot fields, target coordinates and softening lengths to the gravity solver."""

from typing import Any

import numpy as np
from numpy.typing import NDArray
from pynbody import units
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap

from pynbodyext.util.arrays import array_unit_source, scalar_in_units, scaled_values

from ._contract import GravityResult, MeshRefinement
from ._solver import GravityField
from .base import Gravity, KernelKind, TreeOptions


class _Units:
    """The source unit system at preparation, independent of subsequent frame changes."""

    def __init__(self, sim: SimSnap):
        self.length = sim["pos"].units
        self.gm = units.G * sim["mass"].units
        self.context = dict(sim.conversion_context())

    def value(self, values: Any, *, acceleration: bool = False) -> Any:
        if values is None:
            return None
        if np.ma.is_masked(values):
            raise ValueError("Gravity arguments cannot contain masked values.")
        source = array_unit_source(values)
        target = self.gm / self.length**2 if acceleration else self.length
        if isinstance(source, str) or units.is_unit(source):
            return scalar_in_units(source, target, "atol" if acceleration else "length", **self.context)
        if not isinstance(source, SimArray) and not units.has_unit(source):
            return source
        context = {**source.conversion_context(), **self.context}
        converted = scaled_values(np.asarray(source), source.units.ratio(target, **context))
        if converted.ndim and acceleration:
            raise ValueError("atol must be a scalar acceleration.")
        if converted.ndim:
            return converted
        return converted.item()

    def settings(self, options: dict[str, Any]) -> None:
        for key in ("box_size", "split_scale", "origin", "cutoff", "atol"):
            if key in options:
                options[key] = self.value(options[key], acceleration=key == "atol")
        patch = options.get("refinement")
        if isinstance(patch, MeshRefinement):
            width = self.value(patch.width)
            if np.ndim(width) != 0:
                raise ValueError("refinement width must be a scalar length.")
            options["refinement"] = MeshRefinement(self.value(patch.centre), width, patch.mesh)

    def physical(self, result: GravityResult, sim: SimSnap | None = None) -> GravityResult:
        def convert(values: np.ndarray | None, power: int, unit: str) -> SimArray | None:
            if values is None:
                return None
            scale = (self.gm / self.length**power).ratio(unit, **self.context)
            values *= scale
            arr = SimArray(values, unit, copy=False)
            if sim is not None:
                arr.sim = sim
            return arr

        return GravityResult(
            convert(result.potential, 1, "km**2 s**-2"),
            convert(result.acceleration, 2, "km s**-2"),
            convert(result.tidal, 3, "s**-2"),
            result.diagnostics,
        )


def _prepare_gravity(
    sim: SimSnap,
    positions: NDArray[np.float64] | SimArray | None,
    softening: NDArray[np.float64] | SimArray | str | float | None,
    kernel: KernelKind,
    options: dict[str, Any],
    *,
    system: _Units | None = None,
    borrow: bool = True,
) -> tuple[Gravity, NDArray[np.float64] | SimArray | None]:
    """Build the one source owner, borrowing only within a single call."""
    unknown = options.keys() - {"theta", "leaf_capacity", "multipole_order"}
    if unknown:
        raise TypeError(f"Unknown gravity options: {', '.join(sorted(unknown))}")
    system = system or _Units(sim)
    solver = Gravity(
        sim["pos"],
        sim["mass"],
        softening=system.value(softening),
        _borrow=borrow,
        kernel=kernel,
        leaf_capacity=options.get("leaf_capacity", TreeOptions.leaf_capacity),
        multipole_order=options.get("multipole_order", TreeOptions.multipole_order),
    )
    return solver, system.value(positions)


class SnapshotGravityField:
    """Fixed-source queries with snapshot length inputs and physical results.

    Use prepare_gravity to copy the source arrays and retain the units
    and conversion context of the original snapshot. Results are detached
    SimArrays. Rebuild to use a different epoch or coordinate frame.

    Examples
    --------
    >>> import pynbody
    >>> from pynbodyext.gravity import prepare_gravity
    >>> sim = pynbody.new(dm=1)
    >>> sim["pos"].units, sim["mass"].units = "kpc", "Msol"
    >>> sim["mass"][:] = 1e9
    >>> field = prepare_gravity(sim, method="tree")
    >>> assert field.evaluate([[1.0, 0, 0]]).potential[0] < 0
    """

    def __init__(self, field: GravityField, system: _Units, owner: SimSnap | None):
        self._field = field
        self._units = system
        self._owner = owner

    def evaluate(
        self,
        positions: NDArray[np.float64] | SimArray | None = None,
        *,
        source_indices: Any = None,
        target_softening: Any = None,
        quantities: tuple[str, ...] | str = ("potential", "acceleration"),
    ) -> GravityResult:
        """Evaluate particles or targets in the stored source frame.

        Bare lengths use the original snapshot position unit. Omit
        positions for all original particles. Use source_indices and
        target_softening exactly as for calculate_gravity.
        """
        result = self._field.evaluate(
            self._units.value(positions),
            quantities=quantities,
            source_indices=source_indices,
            target_softening=self._units.value(target_softening),
        )
        return self._units.physical(result, self._owner)


def _snapshot_field(
    sim: SimSnap,
    softening: Any,
    method: str,
    threads: int,
    kernel: KernelKind,
    options: dict[str, Any],
    *,
    borrow: bool,
) -> SnapshotGravityField:
    system = _Units(sim)
    tree = {key: options.pop(key) for key in ("leaf_capacity", "multipole_order") if key in options}
    gravity, _ = _prepare_gravity(sim, None, softening, kernel, tree, system=system, borrow=borrow)
    system.settings(options)
    return SnapshotGravityField(gravity.prepare(method, threads=threads, **options), system, sim if borrow else None)


def prepare_gravity(
    sim: SimSnap,
    softening: NDArray[np.float64] | SimArray | str | float | None = None,
    method: str = "tree",
    threads: int = 0,
    *,
    kernel: KernelKind = KernelKind.No,
    **kwargs: Any,
) -> SnapshotGravityField:
    """Keep a fixed field and its unit conversion for repeated target queries.

    Parameters
    ----------
    sim : SimSnap
        Source positions, masses and conversion context.
    softening : float, unit string or array-like, optional
        Source lengths in snapshot coordinates, a common length such as
        "50 pc", or a length SimArray.
    method : str, optional
        Solver for the fixed field, defaulting to the isolated tree.
    threads : int, optional
        Native workers. Zero inherits the runtime setting.
    kernel : KernelKind, optional
        Softening law. Choose one when supplying source lengths.
    **kwargs
        Solver settings as for calculate_gravity, including a box_size
        for periodic fields. Supply targets to evaluate.

    Returns
    -------
    SnapshotGravityField
        A reusable field returning physical, detached SimArrays.

    Notes
    -----
    Source rows, units and cosmological factors are fixed at preparation.
    The original snapshot can be edited or released. Diagnostics use
    source units, including the box, split length and acceleration bound.

    Examples
    --------
    >>> import pynbody
    >>> from pynbody.array import SimArray
    >>> from pynbodyext.gravity import prepare_gravity
    >>> sim = pynbody.new(dm=1)
    >>> sim["pos"].units, sim["mass"].units = "kpc", "Msol"
    >>> sim["mass"][:] = 1e9
    >>> field = prepare_gravity(sim, method="ewald", box_size=SimArray(8.0, "kpc"))
    >>> assert field.evaluate(SimArray([[500.0, 0, 0]], "pc")).acceleration[0, 0] < 0
    >>> assert field.evaluate(quantities="tidal").tidal.shape == (1, 3, 3)
    """
    return _snapshot_field(sim, softening, method, threads, kernel, kwargs, borrow=False)


def calculate_gravity(
    sim: SimSnap,
    positions: NDArray[np.float64] | SimArray | None = None,
    softening: NDArray[np.float64] | SimArray | str | float | None = None,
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
    softening : float, unit string or array-like, optional
        Common or per-source lengths. Select the matching kernel explicitly.
    method : str, optional
        Choose tree (default), direct or fmm for isolated particles.
        Use ewald, tree_ewald, fmm_ewald, pm, p3m, treepm or fmmpm
        with box_size for a periodic cube. Direct with box_size uses
        only the nearest image. Pure PM accepts boundary="isolated".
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
    field = _snapshot_field(sim, softening, method, threads, kernel, kwargs, borrow=True)
    return field.evaluate(
        positions, quantities=quantities, source_indices=source_indices, target_softening=target_softening
    )


def calculate_potential(
    sim: SimSnap,
    positions: NDArray[np.float64] | SimArray | None = None,
    softening: NDArray[np.float64] | SimArray | str | float | None = None,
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
    softening : float | str | array (N,) | SimArray | None, optional
        Softening length(s). Scalars apply a uniform softening; arrays are
        per-particle softenings. If a SimArray is provided, it is converted
        to ``sim["pos"].units`` before passing to the backend.
    method : {"direct", "tree", "fmm", "ewald", "tree_ewald", "fmm_ewald", "pm", "p3m", "treepm", "fmmpm"}, optional
        Supply box_size for Ewald or a mesh. Periodic methods solve for
        density minus its mean. Select boundary="isolated" for padded PM.
    threads : int, optional
        Native worker limit. Zero inherits the runtime setting.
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
    source_indices : integer array, optional
        Original source row per target. Use -1 for external positions.
    target_softening : array-like, optional
        Length per target. Each pair uses the larger of the two lengths.
    box_size : length, optional
        Cubic side. On direct sums this selects nearest images only.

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
    For isolated, unsoftened sources, Phi(x) = -G sum_i m_i/|x_i-x|.
    This expression assumes distinct source and target positions. Specify
    a kernel and compatible softening when modelling finite sources.
    Compare like kernels and units. Use isolated direct sums or the
    periodic Ewald reference as appropriate. Supply the entire modelled
    distribution for periodic gravity. Repeating a cutout omits all
    mass outside that selection.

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
    softening: NDArray[np.float64] | SimArray | str | float | None = None,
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
    softening : float | str | array (N,) | SimArray | None, optional
        Softening length(s). Scalars apply a uniform softening; arrays are
        per-particle softenings. If a SimArray is provided, it is converted
        to ``sim["pos"].units`` before passing to the backend.
    method : {"direct", "tree", "fmm", "ewald", "tree_ewald", "fmm_ewald", "pm", "p3m", "treepm", "fmmpm"}, optional
        Supply box_size for Ewald or a mesh. Periodic methods solve for
        density minus its mean. Select boundary="isolated" for padded PM.
    threads : int, optional
        Native worker limit. Zero inherits the runtime setting.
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
    source_indices : integer array, optional
        Original source row per target. Use -1 for external positions.
    target_softening : array-like, optional
        Length per target. Each pair uses the larger of the two lengths.
    box_size : length, optional
        Cubic side. On direct sums this selects nearest images only.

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
    For isolated, unsoftened sources, a(x) = G sum_i m_i (x_i-x)/|x_i-x|³.
    This expression assumes distinct source and target positions. Specify
    a kernel and compatible softening when modelling finite sources.
    Compare like kernels and units. Use isolated direct sums or the
    periodic Ewald reference as appropriate. Supply the entire modelled
    distribution for periodic gravity. Repeating a cutout omits all
    mass outside that selection.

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
