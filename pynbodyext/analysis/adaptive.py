"""Choose a reproducible detached potential for a declared set of physical targets."""

from collections.abc import Mapping
from typing import Any

import numpy as np
from pynbody.snapshot import SimSnap

from pynbodyext.analysis import potential
from pynbodyext.analysis._potential_search import plan_search, search
from pynbodyext.analysis._potential_sources import Partition, partition_sources, sample_reference, sample_scale
from pynbodyext.analysis.potential import PotentialModel
from pynbodyext.analysis.potential_quality import _assess, _controls, _layout, _limits, _objectives, _reference
from pynbodyext.kernels import expansion
from pynbodyext.kernels.field_diagnostics import reference_limits
from pynbodyext.util._integers import as_integer
from pynbodyext.util.arrays import scalar_in_units

__all__ = ["fit_adaptive_potential", "potential_targets"]


def potential_targets(scale_radius: Any, *, nphi: int = 16, phase: Any = 0.17) -> dict[str, np.ndarray]:
    """Generate deterministic rings in the inner, bar, disk and halo regions.

    Parameters
    ----------
    scale_radius : length
        Positive physical kpc scale. The illustrative core, bar, disk and halo
        include radii from 0.001 to 6 times this scale.
    nphi : int, default 16
        Uniform azimuths per ring, at least five.
    phase : angle, default 0.17
        First azimuth in radians. Change the radii too for an independent
        test of radial interpolation.

    Returns
    -------
    dict
        Cartesian kpc samples grouped by region, aligned with the xy plane.

    See Also
    --------
    fit_adaptive_potential : Select a model for these trajectories or rings.
    potential_quality : Compare a model and reference on named regions.

    Notes
    -----
    The names label sampling geometry. They imply no detection of a bar,
    disk or other structure. Supply measured orbit samples directly when available.

    Examples
    --------
    >>> from pynbodyext.properties import potential_targets
    >>> q = potential_targets("2 kpc", nphi=12)
    >>> assert q["bar"].shape == (36, 3)
    """
    scale = scalar_in_units(scale_radius, "kpc", "scale_radius")
    if scale <= 0:
        raise ValueError("Use a positive scale_radius for target generation.")
    angle = scalar_in_units(phase, "rad", "phase")
    nphi = as_integer(nphi, "nphi", 5)
    a = angle + np.arange(nphi) * (2 * np.pi / nphi)
    rings = {
        "core": ((0.001, 0.05), (0.05, 0.0), (0.15, -0.03)),
        "bar": ((0.3, 0.0), (0.6, 0.0), (1.0, 0.0)),
        "disk": ((0.6, 0.04), (1.5, -0.08), (2.5, 0.12)),
        "halo": ((0.1, 2.0), (3.0, -1.5), (6.0, 1.0)),
    }
    return {
        name: scale * np.vstack([np.column_stack((r * np.cos(a), r * np.sin(a), np.full(nphi, z))) for r, z in levels])
        for name, levels in rings.items()
    }


def _samples(
    targets: Any, validation: Any, parts: dict[str, Partition], context: dict[str, float]
) -> tuple[np.ndarray, dict[str, slice], np.ndarray, dict[str, slice]]:
    if targets is None or isinstance(targets, str):
        half = sample_scale(parts)
        if half <= 0:
            raise ValueError("Supply explicit targets for a vanishing half-mass radius.")
        presets = potential_targets(half)
        if targets is not None and targets != "auto":
            if targets not in presets:
                raise ValueError("Choose core, bar, disk, halo, auto or Cartesian target points.")
            presets = {targets: presets[targets]}
        targets = presets
    q, regions = _layout(targets, context)
    if validation is None:
        return q, regions, np.empty((0, 3)), {}
    check, areas = _layout(validation, context)
    row = np.dtype([("x", float), ("y", float), ("z", float)])
    if np.intersect1d(q.view(row), check.view(row)).size:
        raise ValueError("Use disjoint selection and validation positions.")
    return q, regions, check, areas


def _truth(
    parts: dict[str, Partition],
    goal: str,
    reference: Any,
    points: np.ndarray,
    regions: dict[str, slice],
    areas: dict[str, slice],
    limits: Any,
    floor: float,
    theta: float | str,
    order: int,
    checks: int,
    threads: int,
    tolerance: dict[str, float],
) -> tuple[tuple[np.ndarray, ...], dict[str, Any]]:
    if goal == "smooth":
        if reference is None or theta:
            raise ValueError("For a smooth goal supply an independent reference and no tree reference_theta.")
        return _reference(reference, points), {"kind": "external", "passed": None}
    if goal != "particles" or reference is not None:
        raise ValueError("Choose particles with a softened solver or smooth with an external reference.")
    needing_derivatives = any({"density", "tidal"} & b.keys() for b in _limits(limits, regions | areas).values())
    return sample_reference(
        parts,
        points,
        regions,
        areas,
        floor,
        theta=theta,
        order=order,
        checks=checks,
        threads=threads,
        derivatives=needing_derivatives,
        tolerance=tolerance,
    )


def _sample_limits(limits: Any, areas: dict[str, slice]) -> Any:
    if limits is None:
        return None
    return {k: v for k, v in limits.items() if not isinstance(v, Mapping) or k in areas}


def fit_adaptive_potential(
    positions: Any,
    masses: Any = None,
    *,
    targets: Any = None,
    softening: Any = None,
    goal: str = "particles",
    reference: Any = None,
    validation: Any = None,
    candidates: Any = "auto",
    components: Any = None,
    limits: Any = None,
    max_candidates: int = 48,
    max_terms: int | None = None,
    evaluations: int = 100000,
    protect: Any = (1, 2),
    bootstrap: int = 0,
    seed: int = 0,
    kernel: str = "plummer",
    reference_theta: float | str = 0.0,
    multipole_order: int = 3,
    reference_checks: int = 4,
    reference_limit: Any = 0.01,
    force_floor: Any = 0.0,
    step: Any = None,
    threads: int = 1,
    frame: str = "input",
) -> PotentialModel:
    """Select a conservative potential by comparing regional acceleration and torque errors.

    Parameters
    ----------
    positions : snapshot or array-like
        Centred and unwrapped sources with pos and mass, or (N, 3) in kpc.
        Align the disk with xy. Targets use these same axes and origin.
    masses : array-like, optional
        Nonnegative masses (N,) in Msol for Cartesian input.
    targets : array-like, mapping or str, optional
        Cartesian kpc sample (..., 3), named groups, or core, bar, disk or
        halo. The default uses all four regions at the selected weighted half-mass scale.
    softening : length or array-like, optional
        Positive kpc length per component or active particle for the particle
        reference. Grids require a scalar length within each component.
    goal : {"particles", "smooth"}, default "particles"
        Match the finite softened realization or an independent smooth field.
    reference : tuple or callable, optional
        Required for smooth. Supply potential and acceleration as in
        potential_quality, then optional density and Hessian. Selection rows
        precede validation rows in the concatenated physical sample.
    validation : array-like or mapping, optional
        Disjoint Cartesian positions checked only after selection.
    candidates : str, mapping or sequence, default "auto"
        Choose auto, scf, cylindrical or a sequence of fixed settings. An
        SCF mapping accepts basis, scale_radius, nmax, lmax, symmetry and
        nonnegative shrinkage. Use symmetry="axisymmetric_even" to test
        only even zonal terms. A cylindrical mapping sets kind to cylindrical
        and supplies radii and heights with optional nphi, mmax, theta and
        shrinkage. Filtering a grid requires positive bootstrap. Auto uses
        the exact central_mass option for positive masses at the origin
        with one common Plummer softening.
    components : mapping, optional
        Names to disjoint selection masks or snapshot families inside an
        options mapping. Override weight, kernel, softening and candidates.
        Unselected particles are excluded and counted.
    limits : mapping, optional
        Regional P95 error limits. Force defaults to 0.05, tangential to 0.25
        and resolved m=2 to the tangential limit. Override by metric or region.
    max_candidates : int, default 48
        Maximum scheduled composite fits from the ordered Cartesian product.
    max_terms : int, optional
        Cap retained real coefficients across components.
    evaluations : int, default 100000
        Target count weighting the evaluation work in the cost comparison.
    protect : sequence, default (1, 2)
        Azimuthal orders m or SCF (n, l, m) pairs excluded from shrinkage.
        A symmetry constraint or truncation can still exclude these modes.
    bootstrap : int, default 0
        Number of Poisson resamples from 2 to 256. Each draw repeats gravity
        sampling for any grids. Zero uses SCF influence covariance only.
    seed : int, default 0
        Nonnegative seed for component streams in sorted name order.
    kernel : {"plummer", "spline"}, default "plummer"
        The spline length is its full support radius. SCF applies no kernel.
    reference_theta : float or "auto", default 0
        Direct sum at zero, otherwise tree opening angle up to one.
        Auto calibrates on the selection audit above 25,000 sources and
        falls back to direct if no tree opening passes.
    multipole_order : int, default 3
        Tree derivative order from zero through five, shared by grids and reference.
    reference_checks : int, default 4
        Maximum shell sums per region of each sample, including validation.
    reference_limit : float or mapping, default 0.01
        P95 vector error per region on the particle solver check. A mapping
        adds e.g. tangential or m2 limits. Check full rings for angular modes.
    force_floor : acceleration, default 0
        Absolute zero threshold in (km/s)²/kpc.
    step : length, optional
        Physical kpc step for derivative diagnostics. Default to a local scale.
    threads : int, default 1
        Gravity workers. Zero uses the solver default.
    frame : str, default "input"
        Provenance label for the supplied chart. No centring or rotation is applied.

    Returns
    -------
    PotentialModel
        Detached selected model with a quality record. Inspect quality["passed"]
        before use. If no candidate passes, return the least budget violation.

    See Also
    --------
    potential_targets : Generate rings in a common physical chart.
    AdaptiveExpansion : Run the search as a calculator.
    fit_potential : Fix a spherical basis and orders.
    fit_cylindrical_potential : Fit one specified harmonic grid.
    replay_quality : Recheck a saved comparison.

    Notes
    -----
    Candidate ranking uses deterministic work estimates. Timings depend on
    hardware. A same-particle check includes softening differences and cannot
    measure shot noise. Smooth references must be independently justified.
    A cylindrical grid never extrapolates. The sums and splines use the
    existing gravity solver. SCF with an external reference can run without it.

    Examples
    --------
    >>> from pynbodyext.properties import fit_adaptive_potential
    >>> q = [[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]
    >>> model = fit_adaptive_potential(q, [1e8, 1e8], targets=q, softening=0.1, candidates="scf")
    >>> assert model.quality["search"]["projections"] == 6
    """
    theta = (
        "auto"
        if isinstance(reference_theta, str) and reference_theta == "auto"
        else scalar_in_units(reference_theta, None, "reference_theta")
    )
    tol = reference_limits(reference_limit)
    order = as_integer(multipole_order, "multipole_order", 0)
    threads = as_integer(threads, "threads", 0)
    checks = as_integer(reference_checks, "reference_checks")
    max_candidates = as_integer(max_candidates, "max_candidates")
    max_terms = None if max_terms is None else as_integer(max_terms, "max_terms")
    evaluations = as_integer(evaluations, "evaluations", 0)
    seed = as_integer(seed, "seed", 0)
    bootstrap = as_integer(bootstrap, "bootstrap", 0)
    protect = expansion.protected_modes(protect)
    if bootstrap == 1 or bootstrap > 256:
        raise ValueError("Choose bootstrap zero or 2 through 256.")
    if (not isinstance(theta, str) and not 0 <= theta <= 1) or order > 5:
        raise ValueError("Use reference_theta auto or in [0,1] and multipole_order in [0,5].")
    if not isinstance(frame, str) or not frame.strip():
        raise ValueError("Supply a nonempty frame label.")
    floor, dx = _controls(force_floor, step)
    xyz, mass, context = potential._sources(positions, masses)
    sim = positions if isinstance(positions, SimSnap) else None
    parts, extra = partition_sources(xyz, mass, context, sim, components, candidates, softening, kernel)
    q, regions, check, areas = _samples(targets, validation, parts, context)
    _limits(limits, regions | areas)
    for part in parts.values():
        part.plan(q, context)
        if not bootstrap and any(c["kind"] == "cylindrical" and c["shrinkage"] for c in part.settings):
            raise ValueError("Cylindrical shrinkage requires bootstrap draws.")
    plan = plan_search(list(parts.values()), q, order, max_candidates, max_terms)
    points = np.concatenate((q, check))
    truth, audit = _truth(
        parts, goal, reference, points, regions, areas, limits, floor, theta, order, checks, threads, tol
    )
    training = tuple(a[: len(q)] for a in truth)
    budget = _objectives(_sample_limits(limits, regions), regions, q, training, floor, adaptive=True)
    model, field, report = search(
        parts,
        q,
        regions,
        training,
        budget,
        floor,
        dx,
        plan=plan,
        evaluations=evaluations,
        order=order,
        threads=threads,
        protect=protect,
        bootstrap=bootstrap,
        seed=seed,
    )
    held = None
    if areas:
        test = tuple(a[len(q) :] for a in truth)
        criteria = _objectives(_sample_limits(limits, areas), areas, check, test, floor, adaptive=True)
        held = _assess(model, field, check, areas, test, criteria, floor, dx)
    model["quality"] = dict(
        **report,
        **extra,
        version=1,
        field_id=model._field_id(),
        goal=goal,
        frame=frame,
        reference=audit,
        validation=held,
        target_order=tuple(regions),
        validation_order=tuple(areas),
        passed=bool(
            report["selection"]["passed"] and (held is None or held["passed"]) and audit["passed"] is not False
        ),
        targets={name: q[s].copy() for name, s in regions.items()},
        validation_targets={name: check[s].copy() for name, s in areas.items()},
        reference_values=truth,
        options={
            "max_candidates": max_candidates,
            "max_terms": max_terms,
            "evaluations": evaluations,
            "bootstrap": bootstrap,
            "seed": seed,
            "protect": protect,
            "force_floor": floor,
            "step": dx,
            "multipole_order": order,
            "reference_theta": theta,
            "reference_checks": checks,
            "reference_limit": tol,
            "threads": threads,
        },
    )
    return model
