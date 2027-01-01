"""Read stellar targets separately from the mass catalogue and resolve their orbital features."""

from collections.abc import Mapping
from copy import deepcopy
from typing import Any

import numpy as np
from pynbody import family, units
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap

from pynbodyext.analysis.potential import PotentialModel, fit_potential
from pynbodyext.kernels import circularity as circ
from pynbodyext.kernels.neighbourhood import minimum_image
from pynbodyext.kernels.orbit_units import ENERGY, MOMENTUM, SPEED, physical, vectors
from pynbodyext.util._integers import as_integer
from pynbodyext.util._particle_fields import ParticleFamilyView, check_field_names, stored_field
from pynbodyext.util.arrays import increasing_edges, integer_ids, scalar_in_units
from pynbodyext.util.camera import alignment_basis


def stellar_ids(stars: SimSnap, field: str, *, unique: bool = True) -> np.ndarray:
    """Require supplied, stable keys, including for views with wide unsigned IDs."""
    check_field_names(field)
    if not len(stars):
        return np.empty(0, dtype=np.int64)
    column = stored_field(stars, field)
    if units.has_unit(column) and column.units != units.Unit("1"):
        raise ValueError("Particle IDs must be dimensionless.")
    return integer_ids(column, field, unique=unique)


def _column(sim: SimSnap, name: str, unit: str) -> np.ndarray:
    column = stored_field(sim, name)
    if not units.has_unit(column):
        raise ValueError(f"Snapshot {name} requires units convertible to {unit}.")
    data = physical(column, unit, name, sim.conversion_context())
    if data.shape != ((len(sim), 3) if name in ("pos", "vel") else (len(sim),)):
        raise ValueError(f"Invalid shape for {name}.")
    return data


def mass_sources(sim: SimSnap) -> np.ndarray:
    """Reject accidental stellar-only inputs to automatic and upstream field fits."""
    present = sim.families()
    missing = [f.name for f in (family.gas, family.dm) if f in sim.ancestor.families() and f not in present]
    if missing or not any(f != family.star for f in present):
        raise ValueError(
            "Fit the potential on the full mass selection including gas and dark matter, "
            "or supply an explicit combined potential. Use selection to narrow stellar targets."
        )
    mass = _column(sim, "mass", "Msol")
    if not any(mass[sim[f].get_index_list(sim)].sum() > 0 for f in present if f != family.star):
        raise ValueError("Field fitting requires positive nonstellar mass.")
    return mass


def _source(
    sim: SimSnap, potential: Any, center: np.ndarray, period: float | None
) -> tuple[PotentialModel, dict[str, int]]:
    if potential is not None:
        if not isinstance(potential, dict) or set(potential) not in (
            {"components", "gravity"},
            {"components", "gravity", "quality"},
        ):
            raise TypeError("Supply a PotentialModel or a calculator returning one.")
        return PotentialModel(deepcopy(dict(potential))), {}
    mass = mass_sources(sim)
    xyz = minimum_image(_column(sim, "pos", "kpc") - center, period)
    return fit_potential(xyz, mass), {f.name: len(sim[f]) for f in sim.families()}


def _birth(stars: SimSnap, field: str | None, kind: str) -> tuple[np.ndarray | None, float | None]:
    if kind not in ("time", "scale_factor"):
        raise ValueError("formation_kind must be time or scale_factor.")
    if field is None:
        return None, None
    check_field_names(field)
    if not len(stars):
        return np.empty(0), None
    source = stored_field(stars, field)
    return formation_values(source, field, kind, len(stars), stars.conversion_context())


def formation_values(
    source: Any, field: str, kind: str, count: int, context: dict[str, float], *, single_scale: float | None = None
) -> tuple[np.ndarray, float | None]:
    """Convert formation dates while retaining the precision in which boundaries must be tested."""
    unit = "Gyr" if kind == "time" else "1"
    if kind == "time" and not units.has_unit(source):
        raise ValueError("Formation times require units convertible to Gyr.")
    if single_scale is not None:
        # A sampled scalar has already been promoted into a common unit.
        # Recover the input column before applying the usual clock rules.
        raw = np.asarray(source, float) / single_scale
        single = raw.astype(np.float32)
        if not np.isfinite(single).all() or not np.allclose(raw, single, atol=0, rtol=4e-15):
            raise ValueError("The sampled dates do not round-trip through the declared float32 unit.")
        source = SimArray(single, source.units * single_scale)
    values = physical(source, unit, field, context)
    if values.shape != (count,):
        raise ValueError("Supply one formation coordinate per star.")
    factor = float(source.units.ratio(unit, **context)) if units.has_unit(source) else 1.0
    if kind == "time" and factor < 1 and (1 / factor).is_integer():
        # Divide once by an exact unit count. Multiplication by 0.001 would
        # place 700 Myr one representable value above the 0.7 Gyr boundary.
        values = np.asarray(source, float) / (1 / factor)
    if source.dtype.kind == "f" and source.dtype.itemsize == 4:
        return (values.astype(np.float32) if factor == 1.0 else values), factor
    return values, None


def formation_coordinates(sample: Mapping[str, Any]) -> np.ndarray:
    """Read detached dates in the same physical units as newly measured stars."""
    values, _ = formation_values(sample["formation"], "formation", sample["formation_kind"], len(sample["ids"]), {})
    return values


def formation_boundary(sample: Mapping[str, Any], value: float) -> float:
    """Compare clocks at the precision and in the unit used to store stellar births."""
    factor = sample.get("formation_single_scale")
    dates = sample["formation"]
    if factor is None and dates is not None and dates.dtype == np.float32:
        factor = float(dates.units.ratio("Gyr" if sample["formation_kind"] == "time" else "1"))
    return formation_cut(value, factor)


def formation_cut(value: float, factor: float | None) -> float:
    """Round a boundary in the original clock unit before testing membership."""
    if factor is not None:
        if not np.isfinite(factor) or factor <= 0:
            raise ValueError("Invalid formation coordinate scale.")
        if factor < 1 and (1 / float(factor)).is_integer():
            return float(np.float32(value * (1 / factor))) / (1 / factor)
        return float(np.float32(value / factor)) * factor
    return value


def check_shared_births(a: Mapping[str, Any], b: Mapping[str, Any], i: np.ndarray, j: np.ndarray) -> None:
    """Use formation coordinates, when present, to check the stellar ID namespace."""
    if a["formation"] is None or b["formation"] is None or a["formation_kind"] != b["formation_kind"]:
        return
    first, last = formation_coordinates(a)[i], formation_coordinates(b)[j]
    rounded = any(f.get("formation_single_scale") is not None or f["formation"].dtype == np.float32 for f in (a, b))
    check_birth_values(first, last, rounded)


def check_birth_values(first: np.ndarray, last: np.ndarray, rounded: np.ndarray | bool) -> None:
    """Check matching birth clocks with tolerances set by the less precise column."""
    if not np.allclose(first, last, rtol=np.where(rounded, 2e-7, 1e-12), atol=0.0):
        raise ValueError("Inconsistent formation coordinates for a shared ID. Check the ID namespace.")


def stellar_targets(
    sim: SimSnap,
    center: np.ndarray,
    bulk: np.ndarray,
    period: float | None,
    selection: Any,
    aperture: Any,
    id_field: str,
    formation_field: str | None,
    formation_kind: str,
) -> dict[str, Any]:
    """Read stellar rows in an existing chart, including a parent view for maps."""
    stars = ParticleFamilyView(sim, family.star)
    rows = stars.get_index_list(sim)
    keep = np.ones(len(stars), dtype=bool)
    if selection is not None:
        mask = np.asarray(selection)
        if mask.dtype.kind != "b" or mask.shape != (len(sim),) or np.ma.is_masked(selection):
            raise ValueError("selection must give one unmasked Boolean per active particle.")
        keep &= mask[rows]
    pos = _column(stars, "pos", "kpc") if len(stars) else np.empty((0, 3))
    pos = minimum_image(pos - center, period)
    limit = None
    if aperture is not None:
        limit = scalar_in_units(aperture, "kpc", "aperture", **sim.conversion_context())
        if limit <= 0:
            raise ValueError("aperture must be positive.")
        keep &= np.linalg.norm(pos, axis=1) <= limit
    formed, formation_scale = _birth(stars, formation_field, formation_kind)
    if formed is not None:
        keep &= formed > 0
        formed = formed[keep]
    ids = stellar_ids(stars, id_field)[keep]
    vel = _column(stars, "vel", SPEED)[keep] if keep.any() else np.empty((0, 3))
    mass = _column(stars, "mass", "Msol")[keep] if keep.any() else np.empty(0)
    if (mass < 0).any() or not np.isfinite(mass.sum()):
        raise ValueError("Stellar masses must be nonnegative with a finite total.")
    return {
        "ids": ids,
        "indices": rows[keep],
        "id_field": id_field,
        "aperture": limit,
        "position": SimArray(pos[keep], "kpc"),
        "velocity": SimArray(vel - bulk, SPEED),
        "mass": SimArray(mass, "Msol"),
        "formation_kind": formation_kind,
        "formation_field": formation_field,
        "formation_single_scale": formation_scale,
        "formation": SimArray(formed, "Gyr" if formation_kind == "time" else "1") if formed is not None else None,
    }


def _warnings(levels: dict[str, float], spin: float, min_spin: float) -> tuple[str, ...]:
    warnings = []
    if spin <= min_spin:
        warnings.append("weak_spin")
    for key, limit, label in (
        ("a2", 0.2, "strong_m2"),
        ("retrograde_fraction", 0.1, "counter_rotation"),
        ("inclined_fraction", 0.2, "inclined_motion"),
        ("radial_fraction", 0.2, "radial_motion"),
        ("super_circular_fraction", 0.02, "super_circular"),
        ("force_scatter_p90", 0.1, "nonaxisymmetric_field"),
        ("vertical_force_p90", 0.1, "off_plane_force"),
    ):
        if levels[key] > limit:
            warnings.append(label)
    return tuple(warnings)


def _projection(
    p: np.ndarray,
    v: np.ndarray,
    m: np.ndarray,
    energy: np.ndarray,
    bound: np.ndarray,
    field_ok: np.ndarray,
    axis: Any,
    min_spin: float,
    radii: Any,
    nphi: int,
    context: dict[str, float],
    limits: tuple[float, float, float],
    evaluate: Any,
) -> dict[str, Any]:
    """Choose a reference normal, then normalize by one unique circular orbit."""
    j = np.cross(p, v)
    length = circ.angular_lengths(j, p, v)
    resolved = bound & (length > 0)
    total = np.einsum("i,ij->j", m[resolved], j[resolved])
    norm = np.sum(m[bound] * length[bound])
    spin = float(np.linalg.norm(total) / norm) if norm > 0 else 0.0
    weak = axis is None and spin <= min_spin
    # A temporary basis only permits common empty-output handling. No projections survive a weak axis.
    direction, x, y = alignment_basis(axis if axis is not None else ([0, 0, 1] if weak else total))
    jz = j @ direction
    jp = np.linalg.norm(np.cross(j, direction), axis=1)
    # Use the rotation and cylindrical radius arithmetic of a live face-on
    # grid. One ulp can change annulus membership right on a shared edge.
    xy = np.dot(np.stack((x, y, direction)), p.T).T[:, :2]
    R = np.linalg.norm(xy, axis=1)
    if radii is None:
        radii = circ.radial_grid(np.linalg.norm(p[field_ok], axis=1), limits, direction)
    else:
        radii = increasing_edges(physical(radii, "kpc", "radii", context), "radii").copy()
        if len(radii) < 2 or radii[0] <= 0:
            raise ValueError("Supply at least two positive circular orbit radii.")
    curve = circ.sample_curve(evaluate, direction, radii if not weak else radii[:0], nphi, limits)
    jc, rc, local, ambiguous = circ.lookup(curve, energy, R)
    local[~field_ok] = np.nan
    reason = np.zeros(len(p), dtype=np.int8)
    reason[~field_ok] = 1
    reason[field_ok & ~bound] = 2
    reason[bound & ~np.isfinite(jc)] = 4
    reason[bound & ambiguous] = 5
    if weak:
        reason[bound] = 3
        jz[:] = jp[:] = R[:] = np.nan
    valid = reason == 0
    jc[~valid] = rc[~valid] = np.nan
    epsilon, polar = jz / jc, jp / jc
    levels, profiles = circ.diagnostics(p, v, m, xy, R, epsilon, polar, valid, curve, rc)
    warnings = _warnings(levels, spin, min_spin)
    outcomes = [r["coherence"]["detected"] for r in profiles if r["resolved"]]
    if any(outcomes):
        warnings += ("coherent_m2",)
    if len(set(outcomes)) > 1:
        warnings += ("m2_grid_sensitive",)
    if valid.any() and len(outcomes) < 2:
        warnings += ("m2_underresolved",)
    poles = circ.pole_tensor(j, length, m, bound)
    if np.all(poles["fractions"] >= 0.2):
        warnings += ("opposed_poles",)
    curve_units = {"energy": ENERGY, "radius": "kpc", "vc": SPEED, "jc": MOMENTUM}
    return {
        "axis": np.full(3, np.nan) if weak else direction,
        "auto_axis": axis is None,
        "spin": spin,
        "poles": poles,
        "j": SimArray(j, MOMENTUM),
        "jz": SimArray(jz, MOMENTUM),
        "jp": SimArray(jp, MOMENTUM),
        "jc": SimArray(jc, MOMENTUM),
        "circular_radius": SimArray(rc, "kpc"),
        "cylindrical_radius": SimArray(R, "kpc"),
        "epsilon": epsilon,
        "jp_over_jc": polar,
        "epsilon_local": jz / local,
        "valid": valid,
        "reason": reason,
        "reasons": circ.REASONS,
        "diagnostics": levels,
        "m2_profiles": profiles,
        "warnings": warnings,
        "curve": {k: SimArray(a, curve_units[k]) if k in curve_units else a for k, a in curve.items()},
        "nphi": nphi,
    }


def measure(
    sim: SimSnap,
    *,
    potential: Any,
    center: Any,
    bulk_velocity: Any,
    axis: Any,
    selection: Any,
    aperture: Any,
    box_size: Any,
    id_field: str,
    formation_field: str | None,
    formation_kind: str,
    radii: Any,
    nphi: int,
    min_spin: float,
    energy_scale: Any,
) -> dict[str, Any]:
    """Work in one physical chart. No transform or derived array is installed on the input."""
    context = sim.conversion_context()
    center = vectors(center, "kpc", "center", context).copy()
    bulk = vectors(bulk_velocity, SPEED, "bulk_velocity", context).copy()
    if center.shape != (3,) or bulk.shape != (3,):
        raise ValueError("center and bulk_velocity must be three-vectors.")
    period = None if box_size is None else scalar_in_units(box_size, "kpc", "box_size", **context)
    nphi = as_integer(nphi, "nphi", 4)
    min_spin = scalar_in_units(min_spin, None, "min_spin")
    if not 0 <= min_spin < 1:
        raise ValueError("min_spin must be in [0, 1).")
    model, counts = _source(sim, potential, center, period)
    evaluate = model.compile()
    limits = circ.domain(model.components)
    order = circ.angular_order(model.components)
    if nphi <= order:
        raise ValueError("nphi must exceed the largest retained angular order.")
    targets = stellar_targets(sim, center, bulk, period, selection, aperture, id_field, formation_field, formation_kind)
    p, v, m = (np.asarray(targets[name]) for name in ("position", "velocity", "mass"))
    field_ok = circ.covered(p, limits, singular_origin=circ.point_mass(model.components))
    phi = np.full(len(p), np.nan)
    if field_ok.any():
        phi[field_ok] = evaluate(p[field_ok])[0]
    energy = phi + 0.5 * np.einsum("ij,ij->i", v, v)
    bound = field_ok & (energy < 0)
    if energy_scale is None:
        scale = -float(energy[bound].min()) if bound.any() else np.nan
    else:
        scale = scalar_in_units(energy_scale, ENERGY, "energy_scale", **context)
        if scale <= 0:
            raise ValueError("energy_scale must be positive.")
    projected = _projection(p, v, m, energy, bound, field_ok, axis, min_spin, radii, nphi, context, limits, evaluate)
    check = model.quality_summary(p)
    if check:
        projected.update(check)
        if not check["potential_quality"]["passed"]:
            projected["warnings"] += ("potential_budget_failed",)
        if not check["in_sample_bounds"].all():
            projected["warnings"] += ("potential_outside_sample",)
        rc = np.asarray(projected["circular_radius"])
        matched = circ.sampled_circles(rc, projected["axis"], check["potential_quality"]["sample_bounds_kpc"])
        projected["circle_in_sample_bounds"] = matched
        if (projected["valid"] & ~matched).any():
            projected["warnings"] += ("potential_circle_outside_sample",)
    if nphi <= 2 * order:
        projected["warnings"] += ("angular_aliasing",)
    return dict(
        **targets,
        potential=model,
        source_counts=counts,
        center=SimArray(center, "kpc"),
        bulk_velocity=SimArray(bulk, SPEED),
        box_size=period,
        phi=SimArray(phi, ENERGY),
        energy=SimArray(energy, ENERGY),
        energy_scale=SimArray(scale, ENERGY),
        energy_fraction=energy / scale,
        **projected,
    )
