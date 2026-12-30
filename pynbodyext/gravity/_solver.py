"""Fixed-source gravity queries, shared target semantics and numerical results."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from pynbodyext import _native
from pynbodyext.kernels.gravity_options import EWALD, EXPANSIONS, FMM, HYBRID, MESH, PERIODIC, check_order
from pynbodyext.util.arrays import box_length

from ._hierarchy import Hierarchy
from ._validation import integer, real_array, scalar, worker_limit

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

    from .base import Gravity

_SHAPES = {"potential": (), "acceleration": (3,), "tidal": (3, 3)}


@dataclass(frozen=True)
class MeshRefinement:
    """One optional, smoothly weighted cubic refinement for periodic P³M.

    Parameters
    ----------
    centre : array-like
        Centre of the patch in the same chart as the sources.
    width : float
        Side length including the transition region. Leave room for
        an additional coarse cutoff in the parent box.
    mesh : int
        Cells per axis on the finer padded mesh. The fine spacing
        must be smaller than the parent spacing.

    Notes
    -----
    A particle's weight is one in the inner 80 percent of the side
    and tapers to zero at each face. The product of the two weights
    blends the parent and refined pair interactions. Weights are
    frozen for the evaluation of spatial derivatives.

    Examples
    --------
    >>> from pynbodyext.gravity import Gravity, MeshRefinement
    >>> g = Gravity([[0.98, 0.5, 0.5], [0.02, 0.5, 0.5]], [1.0, 2.0])
    >>> patch = MeshRefinement([0, 0.5, 0.5], width=0.2, mesh=40)
    >>> f = g.prepare("p3m", box_size=1, mesh=32, refinement=patch)
    >>> assert f.evaluate().diagnostics["refinement_sources"] == 2
    """

    centre: ArrayLike
    width: float
    mesh: int


@dataclass(frozen=True)
class GravityResult:
    """Gravity observables in target order, with the numerical configuration.

    Unrequested fields are None. The tidal tensor is the acceleration
    Jacobian, with shape (M, 3, 3). The array interface uses G = 1.
    The snapshot adapter returns physical SimArrays.

    Examples
    --------
    >>> from pynbodyext.gravity import Gravity
    >>> result = Gravity([[0, 0, 0]], [2.0]).solve([[1.0, 0.0, 0.0]], method="direct")
    >>> assert result.potential[0] == -2 and result.acceleration[0, 0] == -2
    >>> assert result.tidal is None
    """

    potential: np.ndarray | None
    acceleration: np.ndarray | None
    tidal: np.ndarray | None
    diagnostics: dict[str, Any]


@dataclass(frozen=True)
class Targets:
    """A borrowed batch. Only implicit targets represent a full self query."""

    points: np.ndarray
    rows: np.ndarray | None
    lengths: np.ndarray | None
    internal: bool

    def slice(self, start: int, stop: int) -> Targets:
        return Targets(
            self.points[start:stop],
            None if self.rows is None else self.rows[start:stop],
            None if self.lengths is None else self.lengths[start:stop],
            False,
        )


def _targets(gravity: Gravity, points: ArrayLike | None, rows: ArrayLike | None, h: ArrayLike | None) -> Targets:
    if points is None:
        if rows is not None or h is not None:
            raise ValueError("Supply explicit positions for particle target options.")
        lengths = (
            None if gravity.softening is None else np.require(gravity.softening, dtype=float, requirements=["C", "A"])
        )
        return Targets(gravity.pos, np.arange(len(gravity.pos), dtype=np.int64), lengths, True)
    p = real_array(points, "positions")
    if p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all():
        raise ValueError("positions must contain finite real coordinates with shape (M, 3).")
    metadata = gravity._target_options(p, rows, h)
    matched = metadata.get("source_indices")
    lengths = metadata.get("target_softening")
    if matched is not None:
        if matched.shape != (len(p),) or np.any(matched < -1) or np.any(matched >= len(gravity.pos)):
            raise ValueError("source_indices must have one valid source row or -1 per target.")
        mask = matched >= 0
        if not np.array_equal(p[mask], gravity.pos[matched[mask]]):
            raise ValueError("source_indices must match target positions.")
    if lengths is not None and (lengths.shape != (len(p),) or not np.isfinite(lengths).all() or np.any(lengths < 0)):
        raise ValueError("target_softening must have one finite nonnegative length per target.")
    return Targets(p, matched, lengths, False)


def _boundary(method: str, boundary: str | None, box: float | None) -> str:
    """Select one physical problem and reject contradictory box metadata."""
    if method in PERIODIC:
        if box is None:
            raise ValueError(f"{method} requires an explicit box_size for the supplied distribution.")
        expected = "isolated" if method == "pm" and boundary == "isolated" else "periodic"
    elif method == "direct":
        expected = "nearest_image" if box is not None else "isolated"
    elif method in ("tree", "fmm"):
        if box is not None:
            raise ValueError(f"Isolated {method} gravity does not take box_size.")
        expected = "isolated"
    else:
        raise ValueError(f"Unknown method: {method}")
    if boundary is not None and boundary != expected:
        raise ValueError(f"Incompatible method={method}, boundary={boundary} and box_size.")
    return expected


def _validate_sources(gravity: Gravity) -> None:
    if not np.isfinite(gravity.pos).all() or not np.isfinite(gravity.mass).all() or np.any(gravity.mass < 0):
        raise ValueError("Gravity requires finite positions and finite nonnegative masses.")
    if gravity.softening is not None:
        if gravity.tree_options.kernel.value is None:
            raise ValueError("softenings require an explicit kernel")
        if not np.isfinite(gravity.softening).all() or np.any(gravity.softening < 0):
            raise ValueError("Source softening must be finite and nonnegative")


def _compensated(method: str, summation: str) -> bool:
    if not isinstance(summation, str) or summation not in ("standard", "compensated"):
        raise ValueError("summation must be standard or compensated.")
    if summation == "compensated" and method not in ("direct", "ewald"):
        raise ValueError("Compensated summation is supported for direct and ewald reference fields.")
    return summation == "compensated"


def _leaf_capacities(method: str, default: int, source: int | None, target: int | None) -> tuple[int, int]:
    capacity = integer(default if source is None else source, "leaf_capacity", 1)
    if target is None:
        return capacity, capacity
    if method not in FMM:
        raise ValueError("target_leaf_capacity requires a dual-tree FMM method.")
    return capacity, integer(target, "target_leaf_capacity", 1)


class GravityField:
    """Prepared solver for one set of sources and numerical choices.

    Construct with Gravity.prepare. Keep the solver's own arrays unchanged
    between queries. The constructor of Gravity copies input arrays.

    Examples
    --------
    >>> from pynbodyext.gravity import Gravity
    >>> field = Gravity([[0.0, 0.0, 0.0]], [1.0]).prepare(method="tree")
    >>> assert field.evaluate([[2.0, 0.0, 0.0]]).potential[0] == -0.5
    >>> assert field.evaluate([[1.0, 0.0, 0.0]], quantities="tidal").tidal[0, 0, 0] == 2
    """

    def __init__(
        self,
        gravity: Gravity,
        method: str,
        *,
        boundary: str | None = None,
        box_size: float | None = None,
        threads: int = 0,
        block_size: int | None = None,
        theta: float = 0.7,
        leaf_capacity: int | None = None,
        target_leaf_capacity: int | None = None,
        multipole_order: int | None = None,
        split_scale: float | None = None,
        tolerance: float | None = None,
        rtol: float | None = None,
        atol: float | None = None,
        error_policy: str = "local",
        summation: str = "standard",
        **options: Any,
    ) -> None:
        boundary = _boundary(method, boundary, box_size)
        self.compensated = _compensated(method, summation)
        if method != "p3m" and "refinement" in options:
            raise ValueError("A local mesh refinement requires method='p3m'.")
        if options and method not in MESH:
            raise TypeError(f"Unknown gravity options: {', '.join(sorted(options))}")
        if method not in (*EWALD, *HYBRID) and (split_scale is not None or tolerance is not None):
            raise ValueError("split_scale and tolerance require a split Green function.")
        if error_policy not in ("local", "bounded"):
            raise ValueError("error_policy must be local or bounded.")
        if method != "fmm" and (rtol is not None or atol is not None or error_policy != "local"):
            raise ValueError("Local force tolerances rtol and atol require the isolated FMM.")
        self.box = None if box_size is None else box_length(box_size)
        self.method = method
        self.gravity = gravity
        self.threads = worker_limit(threads, "threads", 0)
        self.block_size = None if block_size is None else integer(block_size, "block_size", 1)
        self.theta = scalar(theta, "theta")
        defaults = gravity.tree_options
        capacity, target_capacity = _leaf_capacities(
            method, defaults.leaf_capacity, leaf_capacity, target_leaf_capacity
        )
        order = integer(
            defaults.multipole_order if multipole_order is None else multipole_order, "multipole_order", 0, 5
        )
        check_order(method, order)
        _validate_sources(gravity)
        self.diagnostics: dict[str, Any] = {
            "method": method,
            "summation": summation,
            "boundary": boundary,
            "box_size": self.box,
            "kernel": defaults.kernel.name,
            "sources": len(gravity.pos),
            "threads": self.threads,
            "requested_threads": int(threads),
            "block_size": self.block_size,
            "gauge": {"isolated": "infinity", "nearest_image": "nearest_image", "periodic": "zero_mean"}[boundary],
        }
        self.backend: Any = None
        hierarchy = None
        if method in EXPANSIONS or method == "tree":
            hierarchy = Hierarchy(
                gravity,
                self.box or 0.0,
                self.threads,
                self.theta,
                capacity,
                order,
                dual=method in FMM,
                target_capacity=target_capacity,
                bounded=error_policy == "bounded",
                rtol=0.0 if rtol is None else scalar(rtol, "rtol"),
                atol=0.0 if atol is None else scalar(atol, "atol"),
            )
            self.diagnostics.update(hierarchy.diagnostics)
        if method == "fmm":
            self.backend = hierarchy
        elif method in EWALD:
            from ._ewald import Ewald

            assert self.box is not None
            tol = 1e-12 if tolerance is None else tolerance
            self.backend = Ewald(gravity, self.box, self.threads, split_scale, tol, hierarchy, self.compensated)
        elif method == "pm":
            from ._mesh import Mesh

            assert self.box is not None
            self.backend = Mesh(gravity, self.box, self.threads, isolated=boundary == "isolated", **options)
        elif method in HYBRID:
            from ._split import Hybrid

            assert self.box is not None
            self.backend = Hybrid(gravity, self.box, self.threads, split_scale, tolerance, hierarchy, **options)
        if self.backend is not None:
            self.diagnostics.update(self.backend.diagnostics)
        self.hierarchy = hierarchy if method == "tree" else None
        self.tree = None if self.hierarchy is None else self.hierarchy.tree

    def evaluate(
        self,
        positions: ArrayLike | None = None,
        *,
        source_indices: ArrayLike | None = None,
        target_softening: ArrayLike | None = None,
        quantities: tuple[str, ...] | str = ("potential", "acceleration"),
    ) -> GravityResult:
        """Evaluate one or more observables without rebuilding the sources.

        Omit positions for self gravity. Explicit targets use their own
        softening floor and exclude only identified rows. Request "tidal"
        for the acceleration Jacobian.
        """
        names = (quantities,) if isinstance(quantities, str) else tuple(quantities)
        if not names or len(set(names)) != len(names) or not set(names) <= _SHAPES.keys():
            raise ValueError("quantities must select distinct potential, acceleration or tidal fields.")
        targets = _targets(self.gravity, positions, source_indices, target_softening)
        n = len(targets.points)
        diagnostics = dict(self.diagnostics, targets=n, self_query=targets.internal, quantities=names)
        if self.method == "tree" and "tidal" in names:
            diagnostics["tidal_method"] = "tree"
        if not len(self.gravity.pos) or not n:
            values = {name: np.zeros((n, *_SHAPES[name])) for name in names}
        elif self.block_size is None or self.block_size >= n:
            values = self._batch(targets, names, diagnostics)
        else:
            values = {name: np.empty((n, *_SHAPES[name])) for name in names}
            for start in range(0, n, self.block_size):
                stop = min(n, start + self.block_size)
                batch = self._batch(targets.slice(start, stop), names, diagnostics)
                for name in names:
                    values[name][start:stop] = batch[name]
        return GravityResult(values.get("potential"), values.get("acceleration"), values.get("tidal"), diagnostics)

    def _batch(self, targets: Targets, names: tuple[str, ...], diagnostics: dict[str, Any]) -> dict[str, np.ndarray]:
        if self.backend is not None:
            outputs = self.backend.evaluate(targets, "tidal" in names, diagnostics)
            return {k: v for k, v in zip(_SHAPES, outputs, strict=True) if k in names}
        g = self.gravity
        p, rows, h = targets.points, targets.rows, targets.lengths
        result = {}
        if "tidal" in names and self.hierarchy is not None:
            # Keep the legacy potential and force approximations unchanged.
            # The joint Cartesian walk supplies the analytic tensor through
            # degree p-2 and opens across variable pair softening lengths.
            result["tidal"] = self.hierarchy.evaluate(targets, True, diagnostics)[2]
        elif self.tree is None and ("tidal" in names or len(names) > 1 or self.compensated):
            phi, acc, tensor = _native.particle_field(
                g.pos,
                g.mass,
                g.softening,
                g.tree_options.kernel.value,
                p,
                rows,
                h,
                self.box or 0.0,
                self.threads,
                "tidal" in names,
                0.0,
                0.0,
                self.compensated,
            )
            return {k: v for k, v in zip(_SHAPES, (phi, acc, tensor), strict=True) if k in names}
        for name in names:
            if name == "tidal":
                continue
            key = name + "s"
            if self.tree is not None:
                if targets.internal:
                    result[name] = getattr(self.tree, "compute_" + key)(self.theta, self.threads)
                else:
                    result[name] = getattr(self.tree, key + "_at_points")(p, self.theta, self.threads, rows, h)
            else:
                direct = getattr(g, "direct_" + key)
                if targets.internal and self.box is None:
                    result[name] = direct(threads=self.threads)
                else:
                    result[name] = direct(p, self.threads, source_indices=rows, target_softening=h, box_size=self.box)
        return result
