"""Evaluate detached potentials against numerical or independent physical references."""

from collections.abc import Mapping
from typing import Any

import numpy as np
from pynbody.units import UnitsException

from pynbodyext.analysis.potential import PotentialModel, _field_values
from pynbodyext.kernels import field_diagnostics as fd
from pynbodyext.kernels.circularity import angular_order, covered, domain
from pynbodyext.kernels.orbit_units import ACCELERATION, ENERGY, Field, physical, vectors
from pynbodyext.util.arrays import scalar_in_units

__all__ = ["potential_quality", "replay_quality"]


def _layout(targets: Any, context: dict[str, float] | None = None) -> tuple[np.ndarray, dict[str, slice]]:
    groups = targets if isinstance(targets, Mapping) else {"targets": targets}
    ranges: dict[str, slice] = {}
    pieces = []
    start = 0
    for name, sample in groups.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Give each target region a nonempty name.")
        points = vectors(sample, "kpc", name, context).reshape(-1, 3)
        if not len(points):
            raise ValueError("Require at least one position per target region.")
        ranges[name] = slice(start, start + len(points))
        pieces.append(points)
        start += len(points)
    if not pieces:
        raise ValueError("Supply one or more target regions.")
    return np.ascontiguousarray(np.concatenate(pieces)), ranges


def _reference(reference: Any, points: np.ndarray) -> tuple[np.ndarray, ...]:
    values = reference(points.copy()) if callable(reference) else reference
    if not isinstance(values, (tuple, list)) or not 2 <= len(values) <= 4:
        raise ValueError("Supply reference (potential, acceleration[, density[, Hessian]]).")
    expected = ((ENERGY, ()), (ACCELERATION, (3,)), (fd.DENSITY, ()), (fd.TIDAL, (3, 3)))
    arrays = []
    for value, (unit, shape) in zip(values, expected[: len(values)], strict=True):
        try:
            array = physical(value, unit, "reference")
        except UnitsException as exc:
            raise ValueError(f"Expected reference values convertible to {unit}.") from exc
        if array.shape != (len(points), *shape):
            raise ValueError(f"Expected reference shape {(len(points), *shape)} in {unit}.")
        arrays.append(array.copy())
    return tuple(arrays)


def _limits(limits: Any, regions: dict[str, slice]) -> dict[str, dict[str, float]]:
    values = fd.normalize_limits(limits) or {"force": 0.05, "tangential": 0.25}
    common = {k: v for k, v in values.items() if not isinstance(v, dict)}
    special = {k: v for k, v in values.items() if isinstance(v, dict)}
    if unknown := special.keys() - regions.keys():
        raise ValueError(f"Invalid region for limits {unknown}.")
    budget = {name: common | special.get(name, {}) for name in regions}
    if not all(budget.values()):
        raise ValueError("Each target region needs error limits.")
    return budget


def _objectives(
    limits: Any,
    regions: dict[str, slice],
    q: np.ndarray,
    ref: tuple[np.ndarray, ...],
    floor: float,
    *,
    adaptive: bool = False,
) -> dict[str, dict[str, float]]:
    """Keep small torques visible and leave angular tests undefined on the axis."""
    budget = _limits(limits, regions)
    if not adaptive and limits is not None:
        return budget
    for name, s in regions.items():
        thresholds = budget[name]
        thresholds.setdefault("force", 0.05)
        if np.any(q[s, :2]):
            thresholds.setdefault("tangential", 0.25)
            modes = fd.residuals(q[s], ref[0][s], ref[1][s], ref[0][s], ref[1][s], floor)
            if modes["m2"]["count"]:
                thresholds.setdefault("m2", thresholds["tangential"])
        elif limits is None:
            thresholds.pop("tangential", None)
    return budget


def _poisson(
    model: PotentialModel, field: Field, points: np.ndarray, step: float | None
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    # Resolve the central scale at the origin. Avoid crossing a cusp and
    # withhold axis derivatives when higher spline harmonics are only C1.
    radius = np.linalg.norm(points, axis=1)
    scales = []
    for c in model.components:
        if c["kind"] == "scf":
            scales.append(c["scale_radius"])
        else:
            scales.append(min(float(c["radii"][1]), float(np.diff(c["heights"]).min())))
    steps = np.maximum(radius, min(scales)) * 0.001 if step is None else np.full(len(points), step)
    ok = np.ones(len(points), dtype=bool)
    for c in model.components:
        if c.get("basis") == "hernquist":
            if step is None:
                steps = np.minimum(steps, radius * 0.01)
            ok &= radius > 2 * steps
        if c["kind"] == "cylindrical" and c["coefficients"].shape[-1] > 5:
            ok &= np.hypot(points[:, 0], points[:, 1]) > 2 * steps
    bounds = domain(model.components)
    for shift in np.eye(3):
        for sign in (-2, 2):
            ok &= covered(points + sign * steps[:, None] * shift, bounds)
    hess = np.full((len(points), 3, 3), np.nan)
    h, laplace = fd.derivatives(field, points[ok], steps[ok])
    hess[ok] = 0.5 * (h + h.transpose(0, 2, 1))
    trace = np.trace(h, axis1=1, axis2=2)
    rho = trace / (4 * np.pi * model.gravity)
    report = {
        "count": len(h),
        "unavailable": int((~ok).sum()),
        "negative": int((rho < 0).sum()),
        "step_kpc": fd.distribution(steps[ok]),
        "density_unit": fd.DENSITY,
        "minimum_density": float(rho.min()) if len(rho) else None,
        "laplacian_absolute": fd.distribution(laplace - trace),
        "antisymmetric": fd.distribution(np.linalg.norm(h - h.transpose(0, 2, 1), axis=(1, 2))),
    }
    return report, hess, ok


def _budget_value(group: dict[str, Any], key: str) -> float | None:
    """Withhold a comparison when required points have no meaningful residual."""
    value = group.get(key, {}).get("p95")
    if value is None:
        return None
    # The fixed Hernquist evaluator defines the central radial vector as
    # zero. This convention cannot certify a gradient at a cusp.
    if group.get("cusp_origin") and key in (
        "force",
        "absolute",
        "zero_absolute",
        "relative",
        "direction",
        "vertical",
        "vertical_absolute",
    ):
        return None
    if key == "force" and group["zero_force"]:
        # The zero subset can be smaller than five percent.
        denom = max(group["force_rms"], group["force_floor"])
        if denom:
            value = max(value, group["zero_absolute"]["max"] / denom)
    if key == "direction" and group["missing_direction"] > group["zero_force"]:
        return None
    mode = key[:2]
    if mode in ("m1", "m2"):
        aliased = group.get(mode + "_alias", False)
        missing_scale = key == mode and group[key]["count"] != group[mode + "_absolute"]["count"]
        missing_phase = key.endswith("_phase") and group[mode + "_missing_phase"]
        if aliased or missing_scale or missing_phase:
            return None
    if key in ("density", "tidal") and group[key]["count"] != group["count"]:
        return None
    return float(value)


def _score(
    groups: dict[str, dict[str, Any]], budget: dict[str, dict[str, float]], mass_error: float | None
) -> dict[str, Any]:
    ratios: dict[str, dict[str, float | None]] = {}
    failed = []
    peak = 0.0
    missing = 0
    for name, group in groups.items():
        ratios[name] = {}
        for key, limit in budget[name].items():
            value = mass_error if key == "mass" else _budget_value(group, key)
            ratios[name][key] = None if value is None else float(value / limit)
            if value is None or value > limit:
                failed.append((name, key))
            if value is None:
                missing += 1
            else:
                peak = max(peak, value / limit)
    return {
        "ratios": ratios,
        "failed": tuple(failed),
        "passed": not failed,
        "score": None if missing else float(peak),
        "missing": missing,
        "max_resolved_ratio": float(peak),
    }


def _assess(
    model: PotentialModel,
    field: Field,
    points: np.ndarray,
    regions: dict[str, slice],
    ref: tuple[np.ndarray, ...],
    budget: dict[str, dict[str, float]],
    floor: float,
    step: float | None,
    *,
    derivatives: bool = True,
    values: tuple[np.ndarray, np.ndarray] | None = None,
) -> dict[str, Any]:
    phi, force = _field_values(field, points) if values is None else values
    if not np.isfinite(phi).all() or not np.isfinite(force).all():
        raise ValueError("Non-finite model values at target positions.")
    order = max((angular_order((c,)) for c in model.components if c.get("symmetry") != "axisymmetric"), default=0)
    groups = {
        name: fd.residuals(
            points[s], phi[s], force[s], ref[0][s], ref[1][s], floor, mmax=order if derivatives else None
        )
        for name, s in regions.items()
    }
    cusp = any(c.get("basis") == "hernquist" for c in model.components)
    for name, group in groups.items():
        group["cusp_origin"] = int(np.count_nonzero(~points[regions[name]].any(axis=1))) if cusp else 0
        nphi = group["ring_nphi_min"]
        group["aliasing_risk"] = nphi is not None and 2 * order >= nphi
        # On a ring with N samples, order N-m aliases into order m.
        for m in (1, 2):
            group[f"m{m}_alias"] = nphi is not None and order >= nphi - m
    mass = float(sum(c["mass"] for c in model.components))
    tail = fd.asymptotic_mass(model.components)
    mass_error = None if tail is None else abs(tail - mass) / mass
    result: dict[str, Any] = {
        "regions": groups,
        "limits": budget,
        "source_mass": mass,
        "asymptotic_mass": tail,
        "mass_error": mass_error,
        "domain_kpc": tuple(float(d) if np.isfinite(d) else None for d in domain(model.components)),
        "units": {
            "length": "kpc",
            "mass": "Msol",
            "potential": ENERGY,
            "force": ACCELERATION,
            "direction": "deg",
            "phase": "deg",
            "torque": ENERGY,
            "hessian": fd.TIDAL,
        },
    }
    if derivatives:
        result["poisson"], h, ok = _poisson(model, field, points, step)
        for name, s in regions.items():
            sel = ok[s]
            if len(ref) >= 3:
                density = np.trace(h[s][sel], axis1=1, axis2=2) / (4 * np.pi * model.gravity)
                truth = ref[2][s][sel]
                groups[name]["density"] = fd.distribution(fd.scaled(density - truth, fd.rms(truth)))
            if len(ref) == 4:
                truth = ref[3][s][sel]
                delta = np.linalg.norm(h[s][sel] - truth, axis=(1, 2))
                groups[name]["tidal"] = fd.distribution(fd.scaled(delta, fd.rms(np.linalg.norm(truth, axis=(1, 2)))))
    result.update(_score(groups, budget, mass_error))
    return result


def _controls(force_floor: Any, step: Any) -> tuple[float, float | None]:
    floor = scalar_in_units(force_floor, ACCELERATION, "force_floor")
    dx = None if step is None else scalar_in_units(step, "kpc", "step")
    if floor < 0 or dx is not None and dx <= 0:
        raise ValueError("Use a nonnegative force_floor and a positive step.")
    return floor, dx


def potential_quality(
    model: PotentialModel, targets: Any, reference: Any, *, limits: Any = None, force_floor: Any = 0.0, step: Any = None
) -> dict[str, Any]:
    """Check a fitted potential against a specified field in named physical regions.

    Parameters
    ----------
    model : PotentialModel
        Detached field in the same centred, oriented chart as the targets.
    targets : array-like or mapping
        Cartesian kpc positions (..., 3), optionally grouped by region name.
        Complete uniform azimuth rings of five or more points resolve m=1 and m=2.
    reference : callable or tuple
        Called with all (N, 3) physical points in insertion order, or supply its
        output directly. Return potential (N,) in (km/s)² and acceleration (N, 3)
        in (km/s)²/kpc. Optionally append density in Msol/kpc³ and the Hessian
        of potential (N, 3, 3) in (km/s)²/kpc².
    limits : mapping, optional
        Upper limits on regional P95 errors, optionally overridden by nested
        region mappings. The illustrative defaults are force 0.05 and tangential
        0.25 off the axis, also testing m=2 on complete rings. Missing required diagnostics fail. Angles are in degrees.
    force_floor : acceleration, default 0
        Absolute zero threshold in (km/s)²/kpc, subject to roundoff protection.
    step : length, optional
        Fourth-order derivative stencil spacing in kpc. Default to a local scale.

    Returns
    -------
    dict
        Regional distributions, tested limits and pass flag, unavailable
        derivatives, Poisson diagnostics, valid domain and asymptotic mass.

    See Also
    --------
    direct_field : Evaluate a softened particle reference.
    potential_targets : Generate independent rings at a specified scale.
    replay_quality : Reuse a saved comparison sample and reference.

    Notes
    -----
    A vector error divides by each nonzero reference norm. Component errors
    use that component's regional RMS, falling back to the force scale when
    the reference vanishes. Absolute errors are reported separately. The
    Poisson check compares derivatives of potential and force. A density
    reference is needed for an independent physical check. The field comparison
    alone cannot identify particle noise or guarantee accuracy on other orbits.
    On complete rings angular_resolution reports minimum tangential RMS
    residuals by azimuthal order in acceleration units. These discrete
    least-squares values do not bound P95 or the error at unsampled angles.

    Examples
    --------
    >>> from pynbodyext.properties import fit_potential, potential_quality
    >>> model = fit_potential([[2, 0, 0]], [1e9], scale_radius=1, nmax=0, lmax=0)
    >>> report = potential_quality(model, [[1, 0, 0]], model.evaluate)
    >>> assert report["passed"]
    """
    points, regions = _layout(targets)
    floor, dx = _controls(force_floor, step)
    ref = _reference(reference, points)
    budget = _objectives(limits, regions, points, ref, floor)
    return _assess(model, model._field(), points, regions, ref, budget, floor, dx)


def replay_quality(model: PotentialModel, *, validation: bool | None = None, limits: Any = None) -> dict[str, Any]:
    """Recompute the recorded field errors from a detached adaptive model.

    Parameters
    ----------
    model : PotentialModel
        Adaptive fit with its original physical positions and reference values.
    validation : bool, optional
        Use the disjoint validation targets when available by default. True
        requires this sample. False selects the original search targets.
    limits : mapping, optional
        Replace the recorded thresholds for this check only.

    Returns
    -------
    dict
        Fresh regional diagnostics in the same units as potential_quality.

    See Also
    --------
    fit_adaptive_potential : Record a reference and selection decision.
    potential_quality : Measure errors at new positions or against a new reference.
    PotentialQuality : Screen a field within a calculator graph.

    Notes
    -----
    Reuses the saved reference values and preserves the source model. It does
    not resample particles or change the candidate decision.

    Examples
    --------
    >>> from pynbodyext.properties import fit_adaptive_potential, replay_quality
    >>> fit = fit_adaptive_potential([[2.0, 0.0, 0.0]], [1e9], softening=0.2, candidates="scf")
    >>> assert "core" in replay_quality(fit)["regions"]
    """
    model.check_quality()
    q = model.quality
    if validation is None:
        validation = q["validation"] is not None
    elif not isinstance(validation, bool):
        raise ValueError("validation must be boolean or None.")
    if validation and q["validation"] is None:
        raise ValueError("No independent validation sample in this model.")
    prefix = "validation_" if validation else ""
    sample = {name: q[prefix + "targets"][name] for name in q[prefix + "order" if validation else "target_order"]}
    n = sum(len(v) for v in q["targets"].values())
    rows = slice(n, None) if validation else slice(0, n)
    ref = tuple(a[rows] for a in q["reference_values"])
    if limits is None:
        limits = q["validation" if validation else "selection"]["limits"]
    return potential_quality(
        model, sample, ref, limits=limits, force_floor=q["options"]["force_floor"], step=q["options"]["step"]
    )
