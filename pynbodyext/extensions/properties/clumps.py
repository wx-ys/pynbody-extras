"""Connected image segments and density hierarchies of particle groups."""

from collections.abc import Callable, Iterator
from typing import Any

import numpy as np
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap
from scipy.spatial import cKDTree

from pynbodyext._assembly import builtin_calculator
from pynbodyext.calculate.nodes._sequences import freeze_axis
from pynbodyext.calculate.nodes.properties import PropertyBase
from pynbodyext.calculate.params import RuntimeValueResolver, resolve_value_for
from pynbodyext.calculate.params.fields import Param
from pynbodyext.calculate.runtime.runtime import CalcRuntime
from pynbodyext.extensions._shared.neighbourhood import coordinates
from pynbodyext.filters.filt import ValueLike
from pynbodyext.util._integers import check_integer
from pynbodyext.util._particle_fields import _real_scalar, gas_scalar
from pynbodyext.util.arrays import increasing_edges as _boundaries
from pynbodyext.util.deps import _native_symbol

__all__ = ["ParticleClumps"]

_DENSITY = "Msol kpc^-3"
_GroupKernel = Callable[..., tuple[np.ndarray, np.ndarray] | None]


def _components(xyz: np.ndarray, box_size: float | None, link: float) -> Iterator[np.ndarray]:
    """Traverse one component at a time without materializing the full pair graph."""
    tree = cKDTree(xyz, boxsize=box_size)
    unseen = np.ones(len(xyz), dtype=bool)
    queue = np.empty(len(xyz), dtype=np.intp)
    remaining = len(xyz)
    for start in range(len(xyz)):
        if not unseen[start]:
            continue
        queue[0] = start
        unseen[start] = False
        remaining -= 1
        head, end = 0, 1
        while head < end and remaining:
            near = np.asarray(tree.query_ball_point(xyz[queue[head]], link), dtype=np.intp)
            new = near[unseen[near]]
            unseen[new] = False
            queue[end : end + len(new)] = new
            end += len(new)
            remaining -= len(new)
            head += 1
        yield queue[:end]


def _native_groups() -> _GroupKernel | None:
    return _native_symbol("clump_groups")


def _particle_order(xyz: np.ndarray) -> np.ndarray | None:
    """Borrow a private pynbody tree's permutation without touching the snapshot's SPH state."""
    from pynbody.kdtree import KDTree

    if not xyz.flags.aligned or not callable(getattr(KDTree, "serialize", None)):
        return None
    # pair_blocks omits coincident particles. Use the tree's spatial order
    # for locality and walk only particles still eligible for the component.
    tree = KDTree(xyz, np.broadcast_to(1.0, len(xyz)), leafsize=16, num_threads=1)
    state = tree.serialize()
    if not isinstance(state, tuple) or len(state) != 5:
        return None
    order = state[3]
    if not isinstance(order, np.ndarray) or order.dtype != np.intp or order.shape != (len(xyz),):
        return None
    return order


def _groups(
    xyz: np.ndarray,
    active: np.ndarray | None,
    box: float | None,
    link: float,
    minimum: int,
    kernel: _GroupKernel | None,
    order: np.ndarray | None,
) -> Iterator[np.ndarray]:
    if kernel is not None and order is not None:
        result = kernel(xyz, order, active, box, link, minimum)
        if result is not None:
            members, offsets = result
            for i in range(len(offsets) - 1):
                yield members[offsets[i] : offsets[i + 1]]
            return
    selected = np.flatnonzero(active) if active is not None else None
    for group in _components(xyz if selected is None else xyz[selected], box, link):
        if len(group) >= minimum:
            yield group if selected is None else selected[group]


@PropertyBase.dataclass
class ParticleClumps(PropertyBase[dict[str, Any]]):
    """Find friends-of-friends groups and nested density contours.

    Parameters
    ----------
    linking_length : length
        Maximum separation for a pair link, bare in position units.
    density_thresholds : sequence, optional
        Increasing lower limits in Msol/kpc³.
    density_field : str, default "rho"
        Particle quantity used for density cuts.
    min_particles : int, default 2
        Minimum retained membership.
    box_size : length, optional
        Period of a cubic box.
    binding : bool, default False
        Compute isolated binding diagnostics for retained groups.
    softening : length, default 0
        Gravitational softening for the binding calculation.
    thermal_field : str, optional
        Specific thermal energy for the binding calculation.

    Returns
    -------
    dict
        .run(sim).value contains member labels, group masses in Msol, counts,
        hierarchy and optional energy diagnostics.

    See Also
    --------
    ClumpCatalogue : Select groups and report rejection reasons.

    Notes
    -----
    Edges join particles at most linking_length apart in 3-D. Numeric lengths
    use position units. A positive box_size enables a periodic cubic box
    and is also returned as a physical length in kpc.
    Omit density_thresholds for one level containing all selected particles.
    Otherwise each level uses particles at or above its increasing density
    threshold (numbers in Msol/kpc³). The density field must be supplied.
    Apply family, temperature and other selection criteria before grouping.

    labels[level, particle] uses zero for unassigned particles and global
    one-based group IDs in level then input order. For ID i+1, level[i],
    count[i], mass[i], parent[i] (zero for roots) and is_leaf[i] describe
    that group. Even single-child branches retain their levels. Groups on
    different levels can contain the same mass.

    binding=True also evaluates SelfBinding on each retained group, returning
    potential_energy, kinetic_energy, thermal_energy, total_energy and
    is_bound without pruning members. Unwrap any periodic
    boundaries before computing isolated binding energies. A stored gas
    specific energy field can supply the optional thermal contribution.

    Examples
    --------
    Use two 1 Msol gas particles at (0.5, 0.5, 0.5) and (1.5, 0.5, 0.5) kpc.

    >>> import numpy as np
    >>> from pynbodyext.properties import ParticleClumps
    >>> groups = ParticleClumps("1.1 kpc")(gas)
    >>> np.testing.assert_array_equal(groups["count"], [2])
    >>> np.testing.assert_allclose(groups["mass"].in_units("Msol"), [2])
    """

    signature_name = "pynbodyext.properties.ParticleClumps"

    linking_length: Param[ValueLike] = Param(field_name="pos")
    density_thresholds: Param[Any] = Param(default=(), target_units=_DENSITY, kw_only=True)
    density_field: str = Param.static(default="rho", kw_only=True)
    min_particles: int = Param.static(default=2, kw_only=True)
    box_size: Param[Any] = Param(default=None, field_name="pos", kw_only=True)
    binding: bool = Param.static(default=False, kw_only=True)
    softening: Param[ValueLike] = Param(default=0.0, field_name="pos", kw_only=True)
    thermal_field: str | None = Param.static(default=None, kw_only=True)

    def __post_init__(self) -> None:
        freeze_axis(self, "density_thresholds")
        check_integer(self.min_particles, "min_particles")
        if not isinstance(self.density_field, str) or not self.density_field.strip():
            raise ValueError("density_field must be a nonempty field name.")
        if not isinstance(self.binding, bool):
            raise ValueError("binding must be a boolean.")

    def resolve_params(self, runtime: CalcRuntime) -> dict[str, Any]:
        """Resolve individual density thresholds in Msol kpc^-3 before linking particles."""
        values = super().resolve_params(runtime)
        cuts = values["density_thresholds"]
        if isinstance(cuts, (list, tuple)):
            resolver = RuntimeValueResolver(runtime.ctx, runtime.input, ("init", "density_thresholds"))
            values["density_thresholds"] = [resolve_value_for(resolver, cut, target_units=_DENSITY) for cut in cuts]
        return values

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, Any]:
        """Find friends-of-friends groups with optional nested density cuts and binding diagnostics."""
        link = params.linking_length
        if not _real_scalar(link) or not 0 < link < np.inf:
            raise ValueError("linking_length must be a finite positive length.")
        if not _real_scalar(params.softening) or not 0 <= params.softening < np.inf:
            raise ValueError("softening must be a finite nonnegative length.")
        if not params.binding and (params.softening or params.thermal_field is not None):
            raise ValueError("softening and thermal_field require binding=True.")
        if params.binding and params.box_size is not None:
            raise ValueError("For isolated binding, unwrap positions and omit box_size.")
        budget = (
            builtin_calculator("pynbodyext.properties.SelfBinding")(
                softening=params.softening, thermal_field=params.thermal_field
            )
            if params.binding
            else None
        )
        cuts = _boundaries(params.density_thresholds, "density_thresholds")
        if cuts.size and cuts[0] < 0:
            raise ValueError("density_thresholds must be nonnegative.")
        xyz, scale = coordinates(sim, params.box_size)
        mass = gas_scalar(sim, "mass", "Msol", readonly=True)
        density = gas_scalar(sim, params.density_field, _DENSITY, readonly=True) if cuts.size else None
        labels = np.zeros((max(1, len(cuts)), len(sim)), dtype=np.intp)
        parents: list[int] = []
        counts: list[int] = []
        levels: list[int] = []
        masses: list[float] = []
        energies: dict[str, list[float]] = {key: [] for key in ("potential", "kinetic", "thermal", "total")}
        bound: list[bool] = []
        kernel = _native_groups()
        order = None
        for level, row in enumerate(labels):
            active = None if density is None else density >= cuts[level]
            if (len(sim) if active is None else np.count_nonzero(active)) < params.min_particles:
                break
            if level == 0 and kernel is not None:
                order = _particle_order(xyz)
            for members in _groups(xyz, active, params.box_size, link, params.min_particles, kernel, order):
                parents.append(int(labels[level - 1, members[0]]) if level else 0)
                row[members] = len(parents)
                counts.append(len(members))
                levels.append(level)
                masses.append(float(mass[members].sum()))
                if budget is not None:
                    result = budget(sim[np.sort(members)])
                    for key, column in energies.items():
                        column.append(float(result[key]))
                    bound.append(bool(result["is_bound"]))
        parent = np.asarray(parents, dtype=np.intp)
        output: dict[str, Any] = {
            "labels": labels,
            "density_thresholds": SimArray(cuts.copy(), _DENSITY),
            "parent": parent,
            "level": np.asarray(levels, dtype=np.intp),
            "is_leaf": np.bincount(parent, minlength=len(parents) + 1)[1:] == 0,
            "count": np.asarray(counts, dtype=np.intp),
            "mass": SimArray(masses, "Msol"),
        }
        if params.box_size is not None:
            output["box_size"] = SimArray(params.box_size * scale, "kpc")
        if budget is not None:
            for key, column in energies.items():
                output[f"{key}_energy"] = SimArray(column, "Msol km^2 s^-2")
            output["is_bound"] = np.asarray(bound, dtype=bool)
        return output
