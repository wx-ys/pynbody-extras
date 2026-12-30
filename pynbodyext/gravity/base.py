"""Particle gravity with reusable sources and numerical units.

Use Gravity.solve for one query or Gravity.prepare to retain a tree,
Fourier coefficients or a mesh. The isolated default is Barnes–Hut.
A box on a direct query selects nearest images. For a cubic periodic
Poisson problem select Ewald or a mesh method and supply the box size.

Softening and kernels
---------------------
Softening is controlled by ``softening``:

- ``None``: no softening (pure Newtonian),
- scalar ``float``: same softening for all particles,
- array ``(N,)``: per-particle softening.

The softening kernel is selected via :class:`KernelKind`:

- ``KernelKind.No``: Newtonian (no kernel),
- ``KernelKind.Plummer``: Plummer-like softening,
- ``KernelKind.Spline``: spline softening.

Quickstart
----------
Compute accelerations for a particle set (TreeBH):

>>> import numpy as np
>>> from pynbodyext.gravity import Gravity, KernelKind
>>> pos = np.random.default_rng(31).random((512, 3))
>>> mass = np.ones(len(pos))
>>> g = Gravity(pos, mass, softening=0.01, kernel=KernelKind.Spline)
>>> acc = g.tree_accelerations(theta=0.7)

Evaluate at arbitrary target points (direct summation):

>>> targets = np.array([[0.5, 0.5, 0.5], [0.1, 0.2, 0.3]], dtype=np.float64)
>>> pot = g.direct_potentials(positions=targets, threads=4)
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any

import numpy as np

try:
    from pynbodyext._native import (
        Octree as _Octree,
        direct_accelerations_at_points_py as _direct_accelerations_at_points_py,
        direct_accelerations_py as _direct_accelerations_py,
        direct_potentials_at_points_py as _direct_potentials_at_points_py,
        direct_potentials_py as _direct_potentials_py,
    )
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "pynbodyext.gravity requires the C++ extension module `pynbodyext._native` to be built. "
        "Install pynbodyext with C++ enabled or build the native bindings with pip install -e ."
    ) from exc

from pynbodyext.log import logger

from ._solver import GravityField
from ._validation import real_array

if TYPE_CHECKING:
    from numpy.typing import ArrayLike, NDArray

    from ._contract import GravityResult

__all__ = ["Gravity"]


class KernelKind(Enum):
    """Softening kernel used in gravitational particle pairs.

    Notes
    -----
    Use the full support radius for the compact spline. Plummer softening
    changes even the long-range field. The native particle kernels use
    the larger of the source and target lengths for each pair. Pure PM
    uses the mesh resolution and assignment rule.

    Examples
    --------
    Select a softening law in tree configuration before supplying the physical
    source data. This check does not start a force calculation.

    >>> from pynbodyext.gravity.base import KernelKind
    >>> from pynbodyext.gravity.base import TreeOptions
    >>> options = TreeOptions(kernel=KernelKind.Plummer)
    >>> assert options.kernel is KernelKind.Plummer
    >>> assert KernelKind.Spline is not KernelKind.No
    """

    No = None
    Plummer = 0
    Spline = 1


@dataclass(eq=True, frozen=True)
class TreeOptions:
    """Options controlling Octree construction and multipole accuracy.

    Parameters
    ----------
    leaf_capacity : int, optional
        Requested maximum number of particles per leaf. Coincident sources
        and the depth limit can leave larger leaves. Direct sums apply there.
    multipole_order : int, optional
        Maximum derivative order (0 to 5). Orders 0 and 1 use the monopole.
        At order 3 the force includes the quadrupole and the potential also
        includes the octupole.
    kernel : KernelKind, optional
        Softening kernel kind used by the solver.
    """

    leaf_capacity: int = 8
    multipole_order: int = 3
    kernel: KernelKind = KernelKind.No


def _build_tree(
    positions: NDArray[np.float64],
    masses: NDArray[np.float64],
    softening: NDArray[np.float64] | None,
    options: TreeOptions,
) -> _Octree:
    """Construct an owning tree for the current sources and kernel."""
    return _Octree(positions, masses, options.leaf_capacity, options.multipole_order, softening, options.kernel.value)


def _particle_targets(
    positions: ArrayLike | None,
    kernel: KernelKind,
    source_indices: ArrayLike | None,
    target_softening: ArrayLike | None,
    box_size: float | None = None,
) -> dict[str, Any]:
    """Normalize optional point metadata. The native call verifies each matched position."""
    options: dict[str, Any] = {}
    if source_indices is not None:
        if isinstance(source_indices, (tuple, list)) and any(
            isinstance(x, (bool, np.bool_, np.timedelta64)) or not isinstance(x, (int, np.integer))
            for x in source_indices
        ):
            raise ValueError("source_indices must contain integer source rows or -1.")
        rows = np.asarray(source_indices)
        if (
            np.ma.is_masked(source_indices)
            or rows.dtype.kind not in "iu"
            or (rows.dtype.kind == "u" and np.any(rows > np.iinfo(np.int64).max))
        ):
            raise ValueError("source_indices must contain integer source rows or -1.")
        options["source_indices"] = np.require(rows, dtype=np.int64, requirements=["C", "A"])
    if target_softening is not None:
        if isinstance(target_softening, (tuple, list)) and any(
            isinstance(x, (bool, np.bool_)) or np.ma.is_masked(x) for x in target_softening
        ):
            raise ValueError("target_softening requires real lengths.")
        lengths = np.asarray(target_softening)
        if kernel == KernelKind.No or np.ma.is_masked(target_softening) or lengths.dtype.kind not in "iuf":
            raise ValueError("target_softening requires real lengths and a softening kernel.")
        options["target_softening"] = np.require(lengths, dtype=float, requirements=["C", "A"])
    if box_size is not None:
        from pynbodyext.util.arrays import box_length

        options["box_size"] = box_length(box_size)
    if options and positions is None:
        raise ValueError("Supply explicit positions for particle target options.")
    return options


class Gravity:
    """Prepare or evaluate gravitational fields for a fixed set of particles.

    Parameters
    ----------
    positions : array-like of shape (N, 3)
        Particle positions in one chart.
    masses : array-like of shape (N,)
        Nonnegative particle masses.
    softening : None | float | ndarray of shape (N,), optional
        Finite, nonnegative lengths. A scalar applies to all sources.
        An array supplies one length per source. Choose a kernel explicitly
        when supplying lengths. For the spline use the full support radius.
    kernel : KernelKind, optional
        Default kernel used by direct and TreeBH methods unless overridden
        per-call (see method ``kernel=...`` arguments).
    leaf_capacity : int, optional
        Default Octree leaf capacity used for the cached tree.
    multipole_order : int, optional
        Default multipole order used for the cached tree.

    See Also
    --------
    calculate_potential : Use snapshot fields and physical units.
    calculate_acceleration : Evaluate acceleration in snapshot units.

    Notes
    -----
    For an unsoftened target away from the sources the direct potential
    is -sum(m_i / r_i) with G = 1. Use consistent length and mass units.
    The solver copies the source arrays. Keep those copies unchanged.
    Rebuild the solver after changing the source particles.
    The cached Octree (property :pyattr:`tree`) is built lazily on first access.
    Calls to :meth:`tree_potentials` or :meth:`tree_accelerations` may
    request a tree with different options, built on demand.

    Examples
    --------
    Two equal masses give zero acceleration and a negative potential
    at their midpoint. Use the compiled gravity extension.

    >>> import numpy as np
    >>> from pynbodyext.gravity import Gravity, KernelKind
    >>> pos = np.array([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    >>> mass, target = np.array([2.0, 2.0]), np.zeros((1, 3))
    >>> g = Gravity(pos, mass)
    >>> np.testing.assert_allclose(g.direct_potentials(target), [-4.0])
    >>> np.testing.assert_allclose(g.direct_accelerations(target), 0.0)

    Pass a common softening length or one per source.

    >>> soft = Gravity(pos, mass, softening=0.02, kernel=KernelKind.Plummer)
    >>> np.testing.assert_allclose(soft.direct_potentials(target), [-4 / np.sqrt(1 + 0.02**2)])
    >>> eps = np.array([0.05, 0.01])
    >>> g = Gravity(pos, mass, softening=eps, kernel=KernelKind.Spline)
    >>> assert np.isfinite(g.direct_potentials(target)).all()
    """

    def __init__(
        self,
        positions: ArrayLike,
        masses: ArrayLike,
        softening: ArrayLike | None = None,
        kernel: KernelKind = KernelKind.No,
        leaf_capacity: int = TreeOptions.leaf_capacity,
        multipole_order: int = TreeOptions.multipole_order,
        *,
        _borrow: bool = False,
    ) -> None:
        pos = real_array(positions, "positions")
        mass = real_array(masses, "masses")
        if pos.ndim != 2 or pos.shape[1] != 3:
            raise ValueError("positions must be a float64 array of shape (N, 3)")
        if mass.shape != (pos.shape[0],):
            raise ValueError("masses must be a float64 array of shape (N,)")
        soft_arr: NDArray[np.float64] | None
        if softening is None:
            soft_arr = None
        else:
            lengths = real_array(softening, "softening")
            if lengths.ndim == 0:
                soft_arr = (
                    np.broadcast_to(float(lengths), pos.shape[0])
                    if _borrow
                    else np.full(int(pos.shape[0]), float(lengths), dtype=np.float64)
                )
            elif lengths.shape == (pos.shape[0],):
                soft_arr = lengths if _borrow else lengths.astype(np.float64)
            else:
                raise ValueError("softening must be a float64 array of shape (N,)")

        # Internal callers may already own a fixed source copy or borrow it for one call.
        # A reusable Gravity must stay independent of later source edits.
        self.pos = pos if _borrow else pos.astype(np.float64)
        self.mass = mass if _borrow else mass.astype(np.float64)
        self.softening = soft_arr

        self.tree_options = TreeOptions(leaf_capacity, multipole_order, kernel=KernelKind(kernel))
        self._tree: None | _Octree = None  # Lazy initialization

    def _target_options(self, positions: ArrayLike, rows: ArrayLike | None, h: ArrayLike | None) -> dict[str, Any]:
        return _particle_targets(positions, self.tree_options.kernel, rows, h)

    def prepare(self, method: str = "tree", **options: Any) -> GravityField:
        """Build a fixed field for repeated queries with one numerical configuration.

        Keep the returned field and call its evaluate method on each target
        batch. Tree defaults inherit this solver's construction options.
        Isolated fields accept tree, direct or fmm. A direct query with
        box_size uses nearest images. For periodic fields choose ewald,
        tree_ewald, fmm_ewald, pm, p3m, treepm or fmmpm and specify
        box_size. For a padded free-space mesh use pm with box_size
        and boundary="isolated". See GravityField for numerical options.
        """
        return GravityField(self, method, **options)

    def solve(
        self,
        positions: ArrayLike | None = None,
        *,
        method: str = "tree",
        quantities: tuple[str, ...] | str = ("potential", "acceleration"),
        source_indices: ArrayLike | None = None,
        target_softening: ArrayLike | None = None,
        **options: Any,
    ) -> GravityResult:
        """Return selected observables and diagnostics for one batch of targets.

        Default targets are the source particles with the self term removed.
        Pass explicit positions for external points. Optional source_indices
        identify matching particles and target_softening sets pairwise floors.
        Use quantities to select potential, acceleration and optionally
        tidal, the symmetric Jacobian of acceleration. Use prepare to
        retain expensive field construction across calls.
        """
        return self.prepare(method, **options).evaluate(
            positions, quantities=quantities, source_indices=source_indices, target_softening=target_softening
        )

    def _weighted_subset(self, points: np.ndarray, weights: np.ndarray, keep: np.ndarray) -> Gravity:
        """Own a reweighted source subset in a local coordinate chart."""
        h = None if self.softening is None else self.softening[keep]
        return Gravity(points[keep], self.mass[keep] * weights[keep], h, self.tree_options.kernel, _borrow=True)

    def _source_tree(self, points: np.ndarray, capacity: int, order: int) -> _Octree:
        """Reuse the cached chart when possible, or own its periodic reduction."""
        if points is self.pos:
            return self.get_tree(capacity, order)
        return _build_tree(points, self.mass, self.softening, TreeOptions(capacity, order, self.tree_options.kernel))

    def get_tree(
        self, leaf_capacity: int | None = None, multipole_order: int | None = None, kernel: KernelKind | None = None
    ) -> _Octree:
        """Return the cached Octree or build a tree with per-call overrides.

        Each omitted or None option inherits its constructor value. A different
        configuration leaves the cached tree and its defaults unchanged.
        """
        defaults = self.tree_options
        options = TreeOptions(
            leaf_capacity=defaults.leaf_capacity if leaf_capacity is None else leaf_capacity,
            multipole_order=defaults.multipole_order if multipole_order is None else multipole_order,
            kernel=defaults.kernel if kernel is None else KernelKind(kernel),
        )
        if options == defaults:
            return self.tree
        logger.debug(
            "Building new Octree with leaf_capacity=%d, multipole_order=%d",
            options.leaf_capacity,
            options.multipole_order,
        )
        return _build_tree(self.pos, self.mass, self.softening, options)

    @property
    def tree(self) -> _Octree:
        """Octree built for the instance's stored TreeOptions.

        Builds the Octree on first access using the instance's TreeOptions.
        """
        if self._tree is None:
            self._tree = _build_tree(self.pos, self.mass, self.softening, self.tree_options)
        return self._tree

    def direct_potentials(
        self,
        positions: NDArray[np.float64] | None = None,
        threads: int = 0,
        kernel: KernelKind | None = None,
        *,
        source_indices: ArrayLike | None = None,
        target_softening: ArrayLike | None = None,
        box_size: float | None = None,
    ) -> NDArray[np.float64]:
        """Compute gravitational potentials using direct summation.

        Parameters
        ----------
        positions : ndarray (M, 3) or None, optional
            Target positions. If None, evaluate at the internal particle positions.
        threads : int, optional
            Number of threads (0 uses all available).
        kernel : KernelKind or None, optional
            Override kernel for this call. If None, uses the instance default.
        source_indices : integer array (M,), optional
            Exclude this source row per explicit target, or -1 for an external
            point. Matched positions must agree exactly.
        target_softening : array (M,), optional
            Nonnegative lengths for explicit targets. Use the larger length of
            each pair. Omit to use source lengths alone.
        box_size : float, optional
            Positive period for nearest-image displacement of explicit targets.
            No long-range lattice sum is included.

        Returns
        -------
        ndarray (M,)
            Potentials at the target positions (float64).

        Notes
        -----
        With G = 1 the unsoftened potential is -sum(m_j / r_j), where
        r_j is the distance from target to source j. At internal positions
        omit the self term. Plummer softening replaces r_j by
        sqrt(r_j**2 + eps_j**2) at an external point. For internal targets
        use the larger length of each pair. Use calculate_potential for
        physical snapshot units.

        Examples
        --------
        At a particle position only the other mass contributes.

        >>> import numpy as np
        >>> from pynbodyext.gravity import Gravity, KernelKind
        >>> g = Gravity([[-1, 0, 0], [1, 0, 0]], [2, 3], 0.1, KernelKind.Spline)
        >>> np.testing.assert_allclose(g.direct_potentials(), [-1.5, -1.0])

        An external point at a source still feels the softened particle.

        >>> targets = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        >>> pot = g.direct_potentials(positions=targets, threads=2)
        >>> assert pot[0] == -5.0 and pot[1] < -1.0
        >>> pot_plummer = g.direct_potentials(kernel=KernelKind.Plummer)
        >>> assert np.all(pot_plummer > g.direct_potentials())
        """
        k = self.tree_options.kernel if kernel is None else KernelKind(kernel)
        options = _particle_targets(positions, k, source_indices, target_softening, box_size)
        if positions is None:
            return _direct_potentials_py(self.pos, self.mass, threads, self.softening, k.value)
        pos = real_array(positions, "positions")
        return _direct_potentials_at_points_py(self.pos, pos, self.mass, threads, self.softening, k.value, **options)

    def direct_accelerations(
        self,
        positions: NDArray[np.float64] | None = None,
        threads: int = 0,
        kernel: KernelKind | None = None,
        *,
        source_indices: ArrayLike | None = None,
        target_softening: ArrayLike | None = None,
        box_size: float | None = None,
    ) -> NDArray[np.float64]:
        """Compute gravitational accelerations using direct summation.

        Parameters
        ----------
        positions : ndarray (M, 3) or None, optional
            Target positions. If None, evaluate at the internal particle positions.
        threads : int, optional
            Number of threads (0 uses all available).
        kernel : KernelKind or None, optional
            Override kernel for this call. If None, uses the instance default.
        source_indices : integer array (M,), optional
            Exclude this source row per explicit target, or -1 for an external
            point. Matched positions must agree exactly.
        target_softening : array (M,), optional
            Nonnegative lengths for explicit targets. Use the larger length of
            each pair. Omit to use source lengths alone.
        box_size : float, optional
            Positive period for nearest-image displacement of explicit targets.
            No long-range lattice sum is included.

        Returns
        -------
        ndarray (M, 3)
            Accelerations at the target positions (float64).

        Notes
        -----
        With G = 1, a(x) = sum(m_j (x_j - x) / |x_j - x|**3) in the
        unsoftened limit. Internal targets exclude their self term.
        The kernel modifies the radial force with the source softenings.
        Use calculate_acceleration for physical snapshot units.

        Examples
        --------
        Equal softened masses accelerate toward each other.

        >>> import numpy as np
        >>> from pynbodyext.gravity import Gravity, KernelKind
        >>> g = Gravity([[-1, 0, 0], [1, 0, 0]], [2, 2], 0.1, KernelKind.Plummer)
        >>> acc = g.direct_accelerations()
        >>> assert acc[0, 0] > 0 and np.array_equal(acc[0], -acc[1])
        >>> targets = np.zeros((1, 3))
        >>> np.testing.assert_allclose(g.direct_accelerations(positions=targets, threads=2), 0.0)
        >>> acc_spline = g.direct_accelerations(kernel=KernelKind.Spline)
        >>> np.testing.assert_allclose(acc_spline[:, 0], [0.5, -0.5])
        """
        k = self.tree_options.kernel if kernel is None else KernelKind(kernel)
        options = _particle_targets(positions, k, source_indices, target_softening, box_size)
        if positions is None:
            return _direct_accelerations_py(self.pos, self.mass, threads, self.softening, k.value)
        pos = real_array(positions, "positions")
        return _direct_accelerations_at_points_py(self.pos, pos, self.mass, threads, self.softening, k.value, **options)

    def tree_potentials(
        self,
        positions: NDArray[np.float64] | None = None,
        theta: float = 0.7,
        threads: int = 0,
        leaf_capacity: int | None = None,
        multipole_order: int | None = None,
        kernel: KernelKind | None = None,
        *,
        source_indices: ArrayLike | None = None,
        target_softening: ArrayLike | None = None,
    ) -> NDArray[np.float64]:
        """Compute potentials using the TreeBH (Barnes–Hut) solver.

        Parameters
        ----------
        positions : ndarray (M, 3) or None, optional
            Target positions. If None, evaluate at the internal particle positions.
        theta : float, optional
            Finite nonnegative opening angle, capped at one. Zero opens
            every cell. Smaller values generally improve accuracy.
        threads : int, optional
            Number of threads (0 uses all available).
        leaf_capacity : int or None, optional
            Override the Octree leaf capacity. None uses the instance default.
        multipole_order : int or None, optional
            Override the multipole order. None uses the instance default.
        kernel : KernelKind or None, optional
            Override the kernel. None uses the instance default.
        source_indices : integer array (M,), optional
            Exclude this source row per explicit target, or -1 for an external
            point. Matched positions must agree exactly.
        target_softening : array (M,), optional
            Nonnegative lengths for explicit targets. Use the larger length of
            each pair. Omit to use source lengths alone.

        Returns
        -------
        ndarray (M,)
            Potentials (float64).

        Notes
        -----
        Approximate -sum(m_j / r_j) for G = 1 without softening,
        with r_j the distance to source j. Distant accepted cells contribute
        multipoles and opened leaves use direct interactions. The kernel
        selects the softening law. Compare against direct_potentials at
        the same targets and kernel to check the chosen opening angle.

        Examples
        --------
        Check the tree on a fixed sample. Changing the order or kernel
        for one call leaves the default tree intact.

        >>> import numpy as np
        >>> from pynbodyext.gravity import Gravity, KernelKind
        >>> x = np.random.default_rng(4).random((128, 3))
        >>> g = Gravity(x, np.ones(len(x)), 0.03, KernelKind.Spline)
        >>> pot = g.tree_potentials(theta=0.7)
        >>> pot_hi = g.tree_potentials(theta=0.4, multipole_order=5)
        >>> assert np.isfinite(pot).all() and np.isfinite(pot_hi).all()
        >>> targets = np.array([[0.2, 0.3, 0.4]])
        >>> np.testing.assert_allclose(g.tree_potentials(targets, theta=0), g.direct_potentials(targets))
        >>> pot_plum = g.tree_potentials(kernel=KernelKind.Plummer)
        >>> np.testing.assert_array_equal(g.tree_potentials(theta=0.7), pot)
        """
        k = self.tree_options.kernel if kernel is None else KernelKind(kernel)
        options = _particle_targets(positions, k, source_indices, target_softening)
        tree = self.get_tree(leaf_capacity=leaf_capacity, multipole_order=multipole_order, kernel=kernel)
        if positions is None:
            return tree.compute_potentials(theta, threads)
        pos = real_array(positions, "positions")
        return tree.potentials_at_points(pos, theta, threads, **options)

    def tree_accelerations(
        self,
        positions: NDArray[np.float64] | None = None,
        theta: float = 0.7,
        threads: int = 0,
        leaf_capacity: int | None = None,
        multipole_order: int | None = None,
        kernel: KernelKind | None = None,
        *,
        source_indices: ArrayLike | None = None,
        target_softening: ArrayLike | None = None,
    ) -> NDArray[np.float64]:
        """Compute accelerations using the TreeBH (Barnes–Hut) solver.

        Parameters
        ----------
        positions : ndarray (M, 3) or None, optional
            Target positions. If None, evaluate at the internal particle positions.
        theta : float, optional
            Finite nonnegative opening angle, capped at one. Zero opens
            every cell. Smaller values generally improve accuracy.
        threads : int, optional
            Number of threads (0 uses all available).
        leaf_capacity : int or None, optional
            Override the Octree leaf capacity. None uses the instance default.
        multipole_order : int or None, optional
            Override the multipole order. None uses the instance default.
        kernel : KernelKind or None, optional
            Override the kernel. None uses the instance default.
        source_indices : integer array (M,), optional
            Matched source rows to exclude, or -1 for external targets. Open
            the matching branch. Coordinates must agree exactly.
        target_softening : array (M,), optional
            Nonnegative lengths for explicit targets. Apply the maximum pair
            length in leaves and include the target length in the opening test.

        Returns
        -------
        ndarray (M, 3)
            Accelerations (float64).

        Notes
        -----
        Approximate sum(m_j (x_j - x) / r_j**3) for G = 1 without softening,
        with r_j the distance to source j. Distant accepted cells contribute
        multipoles and opened leaves use direct interactions. The kernel
        selects the softening law. Compare against direct_accelerations at
        the same targets and kernel to check the chosen opening angle.

        Examples
        --------
        Evaluate the particles and some separate tracer positions.

        >>> import numpy as np
        >>> from pynbodyext.gravity import Gravity, KernelKind
        >>> rng = np.random.default_rng(5)
        >>> g = Gravity(rng.random((128, 3)), np.ones(128), 0.02, KernelKind.Plummer)
        >>> acc = g.tree_accelerations(theta=0.7)
        >>> targets = rng.random((16, 3))
        >>> acc_t = g.tree_accelerations(positions=targets, theta=0.7, threads=2)
        >>> assert acc.shape == (128, 3) and acc_t.shape == (16, 3)
        >>> acc_spline = g.tree_accelerations(kernel=KernelKind.Spline)
        >>> assert np.isfinite(acc_spline).all()
        """
        k = self.tree_options.kernel if kernel is None else KernelKind(kernel)
        options = _particle_targets(positions, k, source_indices, target_softening)
        tree = self.get_tree(leaf_capacity=leaf_capacity, multipole_order=multipole_order, kernel=kernel)
        if positions is None:
            return tree.compute_accelerations(theta, threads)
        pos = real_array(positions, "positions")
        return tree.accelerations_at_points(pos, theta, threads, **options)
