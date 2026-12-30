"""Partition a centred mass budget and audit its chosen gravitational reference."""

import hashlib
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from pynbody.snapshot import SimSnap

from pynbodyext.analysis import potential
from pynbodyext.analysis.potential_quality import _score
from pynbodyext.kernels import expansion
from pynbodyext.kernels.field_diagnostics import residuals
from pynbodyext.kernels.force_reference import particle_reference
from pynbodyext.kernels.orbit_units import GRAVITY, physical
from pynbodyext.kernels.weighted_quantiles import weighted_percentiles
from pynbodyext.util.arrays import scalar_in_units


@dataclass
class Partition:
    """One source selection with one softening law in the shared physical frame."""

    xyz: np.ndarray
    mass: np.ndarray
    eps: float | np.ndarray | None
    kernel: str
    candidates: Any
    metadata: dict[str, Any]
    settings: list[dict[str, Any]] = field(default_factory=list)
    solver: Any = None

    def plan(self, targets: np.ndarray, context: dict[str, float]) -> None:
        """Choose grid support only after determining the active mass budget."""
        half = self.metadata["half_mass_kpc"]
        central = (
            half == 0
            and self.kernel == "plummer"
            and isinstance(self.eps, float)
            and not np.any(self.xyz[self.mass > 0])
        )
        self.settings = expansion.plans(
            self.candidates, targets, half, self.eps, len(self.mass), context, central=central
        )

    def solver_for(self, order: int) -> Any:
        """Build one lazy source solver for reference and grid queries."""
        if self.solver is None:
            if self.eps is None:
                raise ValueError("The particle reference requires explicit positive softening.")
            self.solver = potential._particle_solver(self.xyz, self.mass, self.eps, self.kernel, multipole_order=order)
        return self.solver

    def resampled_solvers(self, order: int, bootstrap: int, seed: int) -> Iterator[Any]:
        """Rebuild only for new source weights, using a separate grid stream."""
        if self.metadata["positive_count"] < 2 or not bootstrap:
            return
        rng = np.random.default_rng([seed, 1])
        assert self.eps is not None
        for _ in range(bootstrap):
            weights = rng.poisson(1.0, len(self.mass)) * self.mass
            total = float(weights.sum())
            if total > 0:
                weights *= self.metadata["mass"] / total
                yield potential._particle_solver(self.xyz, weights, self.eps, self.kernel, multipole_order=order)


def _mask(selection: Any, sim: SimSnap | None, size: int) -> np.ndarray:
    if isinstance(selection, str):
        if selection == "all":
            return np.ones(size, dtype=bool)
        if sim is None:
            raise ValueError("Named particle families require a snapshot.")
        for family in sim.families():
            if family.name == selection:
                selected = np.zeros(len(sim), dtype=bool)
                selected[sim[family].get_index_list(sim)] = True
                return selected
        raise ValueError(f"Family {selection!r} is absent from this selection.")
    mask = np.asarray(selection)
    if mask.shape != (size,) or mask.dtype.kind != "b" or np.ma.is_masked(selection):
        raise ValueError("Each component needs one unmasked Boolean selection per source row.")
    return mask


def _length(value: Any, rows: np.ndarray, context: dict[str, float]) -> float | np.ndarray | None:
    if value is None:
        return None
    if np.ndim(value) == 0:
        eps = scalar_in_units(value, "kpc", "softening", **context)
        if eps <= 0:
            raise ValueError("Use positive softening.")
        return eps
    lengths = physical(value, "kpc", "softening", context)
    if lengths.shape != rows.shape or (lengths[rows] <= 0).any():
        raise ValueError("Use one positive softening per active row.")
    selected = lengths[rows]
    return float(selected[0]) if np.all(selected == selected[0]) else selected


def _partition(
    xyz: np.ndarray,
    mass: np.ndarray,
    rows: np.ndarray,
    config: Mapping[str, Any],
    context: dict[str, float],
    candidates: Any,
    eps: Any,
    kernel: str,
) -> Partition:
    weight = scalar_in_units(config.get("weight", 1.0), None, "weight")
    if weight <= 0:
        raise ValueError("A component weight must be positive.")
    selected = xyz if rows.all() else xyz[rows]
    masses = (mass if rows.all() else mass[rows]) * weight
    total = float(masses.sum())
    if not 0 < total < np.inf:
        raise ValueError("Each source component requires positive finite total mass.")
    radius = np.linalg.norm(selected, axis=1)
    half = float(weighted_percentiles(radius, masses, 50, method="inverted_cdf"))
    eps = _length(config.get("softening", eps), rows, context)
    kernel = config.get("kernel", kernel)
    if kernel not in ("plummer", "spline"):
        raise ValueError("Use plummer or spline as the particle kernel.")
    choices = config.get("candidates", candidates)
    selection = config["selection"]
    metadata = {
        "selection": selection if isinstance(selection, str) else "mask",
        "count": len(masses),
        "positive_count": int(np.count_nonzero(masses)),
        "mass": total,
        "weight": weight,
        "effective_count": float(1 / np.sum((masses / total) ** 2)),
        "radius_kpc": (float(radius.min()), float(radius.max())),
        "half_mass_kpc": half,
        "kernel": kernel,
        "softening": eps if np.ndim(eps) == 0 else "per_source",
        "softening_range_kpc": None if eps is None else (float(np.min(eps)), float(np.max(eps))),
    }
    if isinstance(eps, np.ndarray):
        # The range alone cannot identify a permutation of the softening lengths.
        metadata["softening_id"] = hashlib.sha256(np.ascontiguousarray(eps, dtype="<f8").data).hexdigest()
    if not isinstance(selection, str):
        metadata["mask_id"] = hashlib.sha256(np.ascontiguousarray(rows, dtype=np.uint8).data).hexdigest()
    return Partition(selected, masses, eps, kernel, choices, metadata)


def partition_sources(
    xyz: np.ndarray,
    mass: np.ndarray,
    context: dict[str, float],
    sim: SimSnap | None,
    components: Any,
    candidates: Any,
    softening: Any,
    kernel: str,
) -> tuple[dict[str, Partition], dict[str, Any]]:
    """Reject overlaps before any gravity work, including duplicate snapshot rows."""
    if components is None:
        components = {"all": {"selection": "all"}}
    if not isinstance(components, Mapping) or not components:
        raise ValueError("Supply named components with explicit source selections.")
    if any(not isinstance(k, str) or not k.strip() for k in components):
        raise ValueError("Component names must be nonempty strings.")
    used = np.zeros(len(xyz), dtype=bool)
    partitions = {}
    for name in sorted(components):
        spec = components[name]
        if not isinstance(spec, Mapping) or "selection" not in spec:
            raise ValueError("Supply selection for every named component.")
        if unknown := spec.keys() - {"selection", "weight", "softening", "kernel", "candidates"}:
            raise ValueError(f"Unknown component settings {unknown}.")
        rows = _mask(spec["selection"], sim, len(mass))
        if (used & rows).any():
            raise ValueError(f"Source selections overlap at component {name!r}.")
        used |= rows
        partitions[name] = _partition(xyz, mass, rows, spec, context, candidates, softening, kernel)
    if sim is not None and sim is not sim.ancestor:
        selected = sim.get_index_list(sim.ancestor)[used]
        if len(np.unique(selected)) != len(selected):
            raise ValueError("Repeated snapshot rows overlap in the source selection.")
    return partitions, {"excluded_count": int((~used).sum()), "excluded_mass": float(mass[~used].sum())}


def sample_scale(parts: dict[str, Partition]) -> float:
    """Use the weighted half-mass radius of the included sources only."""
    if len(parts) == 1:
        return float(next(iter(parts.values())).metadata["half_mass_kpc"])
    radius = np.concatenate([np.linalg.norm(p.xyz, axis=1) for p in parts.values()])
    mass = np.concatenate([p.mass for p in parts.values()])
    return float(weighted_percentiles(radius, mass, 50, method="inverted_cdf"))


def _check_indices(
    groups: dict[str, slice], validation: dict[str, slice], per_region: int
) -> tuple[np.ndarray, dict[str, dict[str, slice]]]:
    indices = []
    regions: dict[str, dict[str, slice]] = {"selection": {}, "validation": {}}
    offset = start = 0
    for section, area in (("selection", groups), ("validation", validation)):
        for name, s in area.items():
            count = min(s.stop - s.start, per_region)
            indices.append(offset + np.linspace(s.start, s.stop - 1, count, dtype=int))
            regions[section][name] = slice(start, start + count)
            start += count
        offset += sum(s.stop - s.start for s in area.values())
    return np.concatenate(indices), regions


def _audit(
    points: np.ndarray,
    phi: np.ndarray,
    force: np.ndarray,
    oracle: np.ndarray,
    acceleration: np.ndarray,
    floor: float,
    tolerance: dict[str, float],
) -> dict[str, Any]:
    errors = residuals(points, phi, force, oracle, acceleration, floor)
    summary = _score({"audit": errors}, {"audit": tolerance}, None)
    errors["passed"] = summary["passed"]
    errors["failed"] = tuple(k for _, k in summary["failed"])
    return errors


def _sample_field(
    parts: dict[str, Partition], points: np.ndarray, theta: float, order: int, threads: int
) -> tuple[np.ndarray, np.ndarray]:
    phi, force = np.zeros(len(points)), np.zeros_like(points)
    for part in parts.values():
        solver = part.solver_for(order)
        if theta:
            phi += solver.tree_potentials(points, theta=theta, threads=threads)
            force += solver.tree_accelerations(points, theta=theta, threads=threads)
        else:
            phi += solver.direct_potentials(points, threads=threads)
            force += solver.direct_accelerations(points, threads=threads)
    phi *= GRAVITY
    force *= GRAVITY
    return phi, force


def _calibrate(
    parts: dict[str, Partition],
    points: np.ndarray,
    regions: dict[str, slice],
    oracle: np.ndarray,
    acceleration: np.ndarray,
    tolerance: dict[str, float],
    floor: float,
    order: int,
    threads: int,
) -> tuple[float, tuple[dict[str, Any], ...]]:
    """Try openings against the independent selection audit. Never tune on the validation sample."""
    if sum(len(p.mass) for p in parts.values()) <= 25000:
        return 0.0, ()
    end = max(s.stop for s in regions.values())
    history = []
    for theta in (0.5, 0.25, 0.125):
        phi, force = _sample_field(parts, points[:end], theta, order, threads)
        errors = {
            name: residuals(points[s], phi[s], force[s], oracle[s], acceleration[s], floor)
            for name, s in regions.items()
        }
        trial = _score(errors, dict.fromkeys(regions, tolerance), None)
        history.append({"theta": theta, **trial})
        if trial["passed"]:
            return theta, tuple(history)
    return 0.0, tuple(history)


def sample_reference(
    parts: dict[str, Partition],
    points: np.ndarray,
    groups: dict[str, slice],
    validation: dict[str, slice],
    floor: float,
    *,
    theta: float | str,
    order: int,
    checks: int,
    threads: int,
    derivatives: bool,
    tolerance: dict[str, float],
) -> tuple[tuple[np.ndarray, ...], dict[str, Any]]:
    """Check either solver against a separately integrated shell sum on a stratified subset."""
    ix, sections = _check_indices(groups, validation, checks)
    oracle = np.zeros(len(ix))
    acceleration = np.zeros((len(ix), 3))
    density = np.zeros(len(points))
    hessian = np.zeros((len(points), 3, 3)) if derivatives else None
    for part in parts.values():
        if part.eps is None:
            raise ValueError("The particle reference requires explicit positive softening.")
        ref = particle_reference(
            part.xyz, part.mass, part.eps, part.kernel, points if derivatives else points[ix], derivatives=derivatives
        )
        if derivatives:
            assert hessian is not None
            oracle += ref[0][ix]
            acceleration += ref[1][ix]
            density += ref[2]
            hessian += ref[3]
        else:
            oracle += ref[0]
            acceleration += ref[1]
    history: tuple[dict[str, Any], ...] = ()
    if isinstance(theta, str):
        theta, history = _calibrate(
            parts, points[ix], sections["selection"], oracle, acceleration, tolerance, floor, order, threads
        )
    phi, force = _sample_field(parts, points, theta, order, threads)
    # Never hide a local solver failure in a global mean. The validation audit
    # is recorded independently and is never involved in choosing a candidate.
    samples = points[ix], phi[ix], force[ix], oracle, acceleration
    report = _audit(*samples, floor, tolerance)
    report.update(
        kind="tree" if theta else "direct",
        theta=theta,
        multipole_order=order,
        calibration=history,
        check_count=len(ix),
        check_indices=ix,
        check="independent_shell_sum",
        tolerance=tolerance,
    )
    report["passed"] = True
    report["failed"] = {}
    for section, ranges in sections.items():
        report[section] = {}
        report["failed"][section] = []
        for name, s in ranges.items():
            region = _audit(points[ix[s]], phi[ix[s]], force[ix[s]], oracle[s], acceleration[s], floor, tolerance)
            report[section][name] = region
            report["passed"] &= region["passed"]
            report["failed"][section].extend((name, key) for key in region["failed"])
    if hessian is not None:
        return (phi, force, density, hessian), report
    return (phi, force), report
