"""Resolve one active selection into a common chart and reusable source solves."""

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, TypeVar

import numpy as np
from pynbody import units
from pynbody.array import SimArray
from pynbody.family import get_family
from pynbody.filt import FamilyFilter
from pynbody.snapshot import SimSnap

from pynbodyext.analysis.potential import PotentialModel, _particle_solver, check_kernel
from pynbodyext.analysis.torque import TORQUE, _errors
from pynbodyext.calculate.nodes.base import CalculatorBase
from pynbodyext.calculate.nodes.properties import PropertyBase
from pynbodyext.calculate.params import RuntimeValueResolver, resolve_value_for
from pynbodyext.calculate.params.fields import Param, record_init_value
from pynbodyext.calculate.runtime import CalcRuntime
from pynbodyext.calculate.store.measurements import Measurement
from pynbodyext.kernels._orbit_units import ACCELERATION, GRAVITY, SPEED, physical, vectors
from pynbodyext.kernels.gravity_options import FMM, MESH, PERIODIC, check_order
from pynbodyext.kernels.neighbourhood import in_compact_chart, periodic_offset
from pynbodyext.util._integers import check_integer
from pynbodyext.util._particle_fields import stored_field
from pynbodyext.util.arrays import box_length, integer_ids, scalar_in_units
from pynbodyext.util.camera import _unit_vector

_Source = np.ndarray | PotentialModel
_T = TypeVar("_T", bound=Measurement)


class _GravityBase(PropertyBase[_T]):
    """Common solver settings and named selectors for gravitational moments."""

    if TYPE_CHECKING:
        check: int  # Declared in each subclass to preserve the torque constructor order.

    sources: Param[Any] = Param(default=None)
    center: Param[Any] = Param(default=(0.0, 0.0, 0.0), kw_only=True)
    axis: Param[Any] = Param(default=(0.0, 0.0, 1.0), kw_only=True)
    softening: Param[Any] = Param(default=0.0, kw_only=True)
    kernel: str = Param.static(default="plummer", kw_only=True)
    method: str = Param.static(default="tree", kw_only=True)
    theta: float = Param.static(default=0.5, kw_only=True)
    leaf_capacity: int = Param.static(default=8, kw_only=True)
    multipole_order: int = Param.static(default=3, kw_only=True)
    box_size: Param[Any] = Param(default=None, kw_only=True)
    mesh: int = Param.static(default=64, kw_only=True)
    assignment: str = Param.static(default="tsc", kw_only=True)
    interlace: bool = Param.static(default=False, kw_only=True)
    split_scale: Param[Any] = Param(default=None, kw_only=True)
    threads: int = Param.static(default=0, kw_only=True)

    def __post_init__(self) -> None:
        check_order(self.method, self.multipole_order)
        if self.method in PERIODIC and self.box_size is None:
            raise ValueError("A periodic solver requires an explicit box_size.")
        if self.method not in MESH and (self.mesh != 64 or self.assignment != "tsc" or self.interlace):
            raise ValueError("Choose a mesh method for mesh, assignment or interlace.")
        if self.split_scale is not None and (self.method not in PERIODIC or self.method == "pm"):
            raise ValueError("split_scale requires a split Green function.")
        check_integer(self.mesh, "mesh", 4)
        if self.assignment not in ("ngp", "cic", "tsc", "pcs") or not isinstance(self.interlace, bool):
            raise ValueError("Choose a valid assignment and Boolean interlace.")
        check_kernel(self.kernel)
        if scalar_in_units(self.theta, None, "theta") < 0:
            raise ValueError("theta must be nonnegative.")
        check_integer(self.threads, "threads", 0)
        check_integer(self.check, "check", 0)
        check_integer(self.leaf_capacity, "leaf_capacity")
        for key in ("sources", "targets"):
            if not hasattr(self, key):
                continue
            groups = named_groups(getattr(self, key))
            for _, value in groups or ():
                if isinstance(value, CalculatorBase) and value.scope.transforms:
                    raise ValueError("Apply transforms to the measurement so all groups share one frame.")
            setattr(self, key, groups)
            record_init_value(self, key, groups)

    def resolve_params(self, runtime: CalcRuntime) -> dict[str, Any]:
        """Resolve each named selector in the same DAG and active view."""
        values = super().resolve_params(runtime)
        for key in ("sources", "targets"):
            if values.get(key) is not None:
                resolver = RuntimeValueResolver(runtime.ctx, runtime.input, ("init", key))
                values[key] = tuple((label, resolve_value_for(resolver, value)) for label, value in values[key])
        return values


def named_groups(groups: Any) -> tuple[tuple[str, Any], ...] | None:
    """Keep order in the recipe, including when the caller used a mapping."""
    if groups is None:
        return None
    if isinstance(groups, str):
        groups = (groups,)
    if isinstance(groups, Mapping):
        groups = tuple(groups.items())
    if not isinstance(groups, (tuple, list)) or not groups:
        raise ValueError("Supply a nonempty mapping of group names or a sequence of families.")
    result: dict[str, Any] = {}
    for item in groups:
        if isinstance(item, str):
            name, value = item, item
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            name, value = item
        else:
            raise ValueError("Supply a group name with each selector.")
        if not isinstance(name, str) or not name.strip() or name in result:
            raise ValueError("Group labels must be unique nonempty strings.")
        result[name] = value
    return tuple(result.items())


def _rows(sim: SimSnap, value: Any) -> np.ndarray:
    if isinstance(value, str):
        if value == "all":
            return np.arange(len(sim))
        value = FamilyFilter(get_family(value, False))(sim)
    mask = np.asarray(value)
    if mask.shape != (len(sim),) or mask.dtype.kind != "b" or np.ma.is_masked(value):
        raise ValueError("Each particle selector must give one unmasked Boolean per active particle.")
    return np.flatnonzero(mask)


def _source(sim: SimSnap, value: Any) -> _Source:
    if isinstance(value, PotentialModel):
        return value
    # A literal field may carry an adaptive decision on recipe replay.
    if isinstance(value, dict) and set(value) in ({"components", "gravity"}, {"components", "gravity", "quality"}):
        model = PotentialModel(value)
        if "quality" in model:
            # Recipe keys coalesce integral floats and ints. The field decision
            # binds the typed coefficients, so restore its physical scalars.
            physical_scalars = {"mass", "scale_radius", "softening", "theta"}
            model["components"] = tuple(
                {k: float(v) if k in physical_scalars and type(v) is int else v for k, v in c.items()}
                for c in model.components
            )
        return model
    return _rows(sim, value)


def _length_array(value: Any, name: str, context: dict[str, float]) -> np.ndarray:
    if isinstance(value, (list, tuple)) and any(
        isinstance(x, str) or units.is_unit(x) or units.has_unit(x) for x in value
    ):
        return np.array([scalar_in_units(x, "kpc", name, **context) for x in value])
    return physical(value, "kpc", name, context)


def _lengths(sim: SimSnap, length: Any) -> np.ndarray:
    context = sim.conversion_context()
    if isinstance(length, Mapping):
        lengths = np.full(len(sim), np.nan)
        for name, value in length.items():
            if not isinstance(name, str) or name == "all":
                raise ValueError("Use a family name for each softening length.")
            rows = _rows(sim, name)
            if np.isfinite(lengths[rows]).any():
                raise ValueError("Provide one length per family.")
            lengths[rows] = scalar_in_units(value, "kpc", "softening", **context)
        if np.isnan(lengths).any():
            raise ValueError("Specify a softening length for every family in the active view.")
        length = lengths
    if isinstance(length, str) and (length in sim.keys() or length in sim.loadable_keys()):
        length = stored_field(sim, length)
        if not units.has_unit(length):
            raise ValueError("Snapshot softening lengths require units.")
    if np.ndim(length) == 0:
        h = np.broadcast_to(scalar_in_units(length, "kpc", "softening", **context), len(sim))
    else:
        h = _length_array(length, "softening", context)
    if h.shape != (len(sim),) or (h < 0).any():
        raise ValueError("Use nonnegative softening, scalar or one per active particle.")
    return h


def _membership(groups: Mapping[str, _Source], size: int, allow_overlap: bool) -> np.ndarray:
    counts = np.zeros(size, dtype=np.intp)
    for group in groups.values():
        if isinstance(group, np.ndarray):
            counts[group] += 1
    if not allow_overlap and np.any(counts > 1):
        raise ValueError("Groups overlap within a catalogue. Choose disjoint groups for a combined budget.")
    return counts


def _target_ids(sim: SimSnap, rows: np.ndarray, field: str) -> np.ndarray:
    """Read a global column or the family-specific column on the selected rows."""
    if not len(rows):
        return np.empty(0, dtype=np.int64)
    if field in sim.keys() or field in sim.loadable_keys():
        return integer_ids(stored_field(sim, field), field)[rows]
    selected = sim[rows]
    parts = []
    for family in selected.families():
        view = selected[family]
        if field not in view.keys() and field not in view.loadable_keys():
            raise ValueError(f"Target family {family.name} is missing ID field {field!r}.")
        parts.append((view.get_index_list(selected), integer_ids(stored_field(view, field), field)))
    dtype = np.result_type(*(part.dtype for _, part in parts))
    if dtype.kind not in "iu":
        if any(np.any(part < 0) for _, part in parts):
            raise ValueError("Use one integer namespace for all target IDs.")
        dtype = np.dtype(np.uint64)
    ids = np.empty(len(rows), dtype=dtype)
    for indices, values in parts:
        ids[indices] = values
    return ids


def tracking(sim: SimSnap, rows: np.ndarray, field: str) -> tuple[np.ndarray, SimArray]:
    """Store exact IDs and detached physical velocities only when requested."""
    ids = _target_ids(sim, rows, field)
    if len(np.unique(ids)) != len(ids):
        raise ValueError("Tracking requires unique target IDs.")
    return ids, target_velocity(sim, rows)


def target_velocity(sim: SimSnap, rows: np.ndarray) -> SimArray:
    """Require stored velocities only for families contributing target rows."""
    ctx = sim.conversion_context()

    def read(view: SimSnap, selection: Any) -> np.ndarray:
        vel = stored_field(view, "vel")
        if not units.has_unit(vel) or vel.shape != (len(view), 3):
            raise ValueError("Tracking requires velocities with physical units.")
        return vectors(vel[selection], SPEED, "vel", ctx)

    try:
        return SimArray(read(sim, rows), SPEED)
    except KeyError:
        selected = sim[rows]
        velocity = np.empty((len(rows), 3))
        for family in selected.families():
            view = selected[family]
            try:
                velocity[view.get_index_list(selected)] = read(view, slice(None))
            except KeyError as exc:
                raise ValueError(f"Target family {family.name} requires stored velocities (vel).") from exc
        return SimArray(velocity, SPEED)


def _repeated_component(sources: Mapping[str, _Source]) -> bool:
    """Detect exact repetitions, including a component reused in a composite model."""
    previous: list[dict[str, Any]] = []
    for source in sources.values():
        if isinstance(source, PotentialModel):
            for c in source.components:
                if any(
                    c.keys() == other.keys() and all(np.array_equal(c[k], other[k]) for k in c) for other in previous
                ):
                    return True
                previous.append(c)
    return False


class Selection:
    """One force chart per invocation. All internal arrays are numeric physical values."""

    def __init__(self, sim: SimSnap, params: Any, *, matrix: bool) -> None:
        self.options = params
        self.sources = (
            {name: _source(sim, value) for name, value in params.sources}
            if params.sources is not None
            else {fam.name: _rows(sim, fam.name) for fam in sim.families()} or {"all": np.arange(len(sim))}
        )
        smooth = tuple(isinstance(value, PotentialModel) for value in self.sources.values())
        self.targets: dict[str, np.ndarray]
        if not matrix:
            self.targets = {"target": _rows(sim, params.target)}
        elif params.targets is not None:
            self.targets = {name: _rows(sim, value) for name, value in params.targets}
        elif any(smooth):
            raise ValueError("Specify particle targets for a matrix with a smooth source.")
        else:
            self.targets = {key: v for key, v in self.sources.items() if isinstance(v, np.ndarray)}
        allow_overlap = getattr(params, "allow_overlap", False)
        counts = _membership(self.sources, len(sim), allow_overlap)
        target_counts = _membership(self.targets, len(sim), allow_overlap)
        self.rows = np.flatnonzero(target_counts)
        used = np.flatnonzero((counts > 0) | (target_counts > 0))
        if sim is not sim.ancestor:
            parent = sim.get_index_list(sim.ancestor)[used]
            if len(np.unique(parent)) != len(used):
                raise ValueError("Repeated particle rows cannot define a unique interaction.")
        period, compact = self._coordinates(sim, used, any(smooth))
        periodic = params.method in PERIODIC
        self.period = period if periodic or params.method == "direct" else None
        self.reference = "ewald" if periodic else "direct"
        self.settings: dict[str, Any] = {
            "threads": params.threads,
            "theta": params.theta,
            "leaf_capacity": params.leaf_capacity,
            "multipole_order": params.multipole_order,
            "box_size": self.period,
        }
        if params.method in MESH:
            self.settings.update(mesh=params.mesh, assignment=params.assignment, interlace=params.interlace)
        if params.split_scale is not None:
            self.settings["split_scale"] = scalar_in_units(
                params.split_scale, "kpc", "split_scale", **sim.conversion_context()
            )
        self.solver_info: dict[str, Any] = {}
        selection = slice(None) if len(self.rows) == len(sim) else self.rows
        self.r = self.levers[selection]
        self.probes = self.field_positions[selection]
        self.m = self.mass[selection]
        self.groups = [np.searchsorted(self.rows, rows) for rows in self.targets.values()]
        self.sample = np.sort(
            np.random.default_rng(0).choice(len(self.rows), min(len(self.rows), params.check), replace=False)
        )
        self.complete = not any(smooth) and bool(np.all(counts == 1) and np.all(target_counts == 1))
        current = getattr(sim, "current_transformation", None)
        self.info = {
            "sources": tuple(self.sources),
            "transformed": current is not None and current() is not None,
            "repeated_component": _repeated_component(self.sources),
            "smooth": smooth,
            "source_count": np.array([len(g) if isinstance(g, np.ndarray) else -1 for g in self.sources.values()]),
            "source_mass": SimArray(
                [
                    self.mass[g].sum() if isinstance(g, np.ndarray) else sum(c["mass"] for c in g.components)
                    for g in self.sources.values()
                ],
                "Msol",
            ),
            "source_overlap": int((counts > 1).sum()),
            "target_overlap": int((target_counts > 1).sum()),
            "uncovered_sources": None if any(smooth) else int((counts == 0).sum()),
            "uncovered_targets": int((target_counts == 0).sum()),
            "center": SimArray(self.center.copy(), "kpc"),
            "axis": self.axis,
            "compact": compact,
            "box_size": SimArray(period, "kpc") if period is not None else None,
            "method": params.method,
            "boundary": "periodic"
            if periodic
            else ("nearest_image" if period and params.method == "direct" else "isolated"),
            "check_method": self.reference if params.check else None,
            "solver_info": self.solver_info,
            "theta": params.theta,
            "kernel": params.kernel,
            "leaf_capacity": params.leaf_capacity,
            "multipole_order": params.multipole_order,
            "softening_range": SimArray([self.h[used].min(), self.h[used].max()], "kpc") if len(used) else None,
            "check_indices": self.rows[self.sample],
            "errors": {},
        }
        if not matrix:
            checks = {
                name: source.quality_summary(self.xyz[self.rows])
                for name, source in self.sources.items()
                if isinstance(source, PotentialModel) and "quality" in source
            }
            if checks:
                self.info.update(
                    # Report field decisions. The typed settings ID belongs to the
                    # original fit, whose scalar types a recipe need not preserve.
                    potential_quality={
                        name: {k: v for k, v in q["potential_quality"].items() if k != "fit_settings_id"}
                        for name, q in checks.items()
                    },
                    in_sample_bounds={name: q["in_sample_bounds"] for name, q in checks.items()},
                )

    def _coordinates(self, sim: SimSnap, used: np.ndarray, smooth: bool) -> tuple[float | None, bool]:
        ctx = sim.conversion_context()
        if not units.has_unit(sim["pos"]) or not units.has_unit(sim["mass"]):
            raise ValueError("Snapshot pos and mass require convertible physical units.")
        self.center = _length_array(self.options.center, "center", ctx)
        if self.center.shape != (3,):
            raise ValueError("center must be one xyz position.")
        self.axis = _unit_vector(self.options.axis)
        self.mass = physical(sim["mass"], "Msol", "mass", ctx)
        if self.mass.shape != (len(sim),) or (self.mass < 0).any() or not np.isfinite(self.mass.sum()):
            raise ValueError("Supply a finite nonnegative mass per particle.")
        self.xyz = vectors(sim["pos"], "kpc", "pos", ctx)
        if self.xyz.shape != (len(sim), 3):
            raise ValueError("Supply a position per particle.")
        # The torque origin sets levers only. Translating field coordinates
        # would move the mesh phase and could round two particles together.
        self.field_positions = self.xyz
        self.h = _lengths(sim, self.options.softening)
        if self.options.box_size is None:
            if self.options.method in PERIODIC:
                raise ValueError("A periodic solver requires an explicit box_size.")
            self.levers = self.xyz - self.center
            return None, True
        if smooth:
            raise ValueError("Unwrap before fitting and evaluating smooth fields. Omit box_size.")
        period = box_length(scalar_in_units(self.options.box_size, "kpc", "box_size", **ctx))
        self.levers = periodic_offset(self.xyz, self.center, period)
        compact = in_compact_chart(self.levers[used], period)
        if self.options.method in ("tree", "fmm") and len(used):
            if not compact:
                raise ValueError("Tree gravity needs a compact common chart. Use direct for minimum images.")
            # A common compact chart guarantees that the shortest displacement
            # from one selected row puts every row in the same unwrapped box.
            self.field_positions = periodic_offset(self.xyz, self.xyz[used[0]], period)
        return period, compact

    def reciprocal_rows(self) -> np.ndarray | None:
        """Match each source to a distinct target by membership, allowing row permutations."""
        if len(self.sources) != len(self.targets):
            return None
        rows = []
        targets = tuple(self.targets.items())
        unused = set(range(len(targets)))
        for name, source in self.sources.items():
            if not isinstance(source, np.ndarray):
                return None
            # Prefer the same label when there are several identical or empty sets.
            found = next((i for i in unused if targets[i][0] == name and np.array_equal(targets[i][1], source)), None)
            if found is None:
                found = next((i for i in sorted(unused) if np.array_equal(targets[i][1], source)), None)
            if found is None:
                return None
            rows.append(found)
            unused.remove(found)
        return np.array(rows)

    def acceleration(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate this source once on the target union and optionally check a direct subsample."""
        group = self.sources[name]
        if isinstance(group, PotentialModel):
            return np.asarray(group.acceleration(self.xyz[self.rows])), np.full(len(self.groups), -1)
        lookup = np.full(len(self.mass), -1, dtype=np.intp)
        lookup[group] = np.arange(len(group))
        overlap = np.array([np.count_nonzero(lookup[t] >= 0) for t in self.targets.values()])
        positive = group[self.mass[group] > 0]
        if not len(positive) or not len(self.rows):
            empty = np.zeros_like(self.r)
            if self.options.check:
                self._check(name, empty[self.sample], empty[self.sample])
            return empty, overlap
        if len(positive) != len(group):
            lookup[group] = -1
            lookup[positive] = np.arange(len(positive))
        skip = lookup[self.rows]
        solver = _particle_solver(
            self.field_positions[positive], self.mass[positive], self.h[positive], self.options.kernel
        )
        targets: dict[str, Any] = {}
        if self.options.method not in FMM or not np.array_equal(self.rows, positive):
            targets.update(positions=self.probes, source_indices=skip, target_softening=self.h[self.rows])
        solution = solver.solve(method=self.options.method, quantities="acceleration", **self.settings, **targets)
        self.solver_info[name] = solution.diagnostics
        a = GRAVITY * solution.acceleration
        if not np.isfinite(a).all():
            raise ValueError("Non-finite force. Distinct coincident particles require positive pair softening.")
        if len(self.sample):
            i = self.sample
            sample = a[i]
            reference = sample
            if self.options.method != "direct":
                reference = (
                    GRAVITY
                    * solver.solve(
                        self.probes[i],
                        method=self.reference,
                        tolerance=1e-14 if self.reference == "ewald" else None,
                        quantities="acceleration",
                        box_size=self.period,
                        threads=self.options.threads,
                        source_indices=skip[i],
                        target_softening=self.h[self.rows[i]],
                    ).acceleration
                )
            self._check(name, sample, reference)
        return a, overlap

    def _check(self, name: str, sample: np.ndarray, reference: np.ndarray) -> None:
        arm = self.m[self.sample, None] * self.r[self.sample]
        self.info["errors"][name] = Measurement(
            acceleration=_errors(sample, reference, ACCELERATION),
            torque=_errors(np.cross(arm, sample), np.cross(arm, reference), TORQUE),
        )
