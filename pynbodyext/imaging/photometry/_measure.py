"""Build detector products and propagate the full uncertainty into source ratios."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from pynbodyext.util.arrays import unit_label_for_storage

from ._diagnostics import diagnostics, fingerprint
from ._model import by_band, geometry
from ._profiles import angular_scale
from ._units import flux_unit
from .result import BandFit, PhotometricFit

if TYPE_CHECKING:
    from ._data import Band
    from ._model import Component
    from ._solve import Problem, Solution


def _fractions(flux: dict[str, float]) -> dict[str, float]:
    total = sum(flux.values())
    return {k: v / total if total > 0 else np.nan for k, v in flux.items()}


_LABELS = {"bulge": "B/T", "disk": "D/T", "bar": "Bar/T"}


def _role_ratios(flux: dict[str, float], roles: dict[str, str]) -> dict[str, float]:
    total = sum(flux.values())
    return {
        label: sum(f for k, f in flux.items() if roles[k] == role) / total if total else np.nan
        for role, label in _LABELS.items()
        if role in roles.values()
    }


def _trial_ratios(problem: Problem, trial: dict[str, Any]) -> dict[str, float]:
    roles = {part.name: part.role for part in problem.parts}
    ratios = {}
    for band in problem.bands:
        flux = {k: trial["params"][by_band(k + ".flux", band.name)] for k in roles}
        ratios.update({by_band(k, band.name): v for k, v in _role_ratios(flux, roles).items()})
    return ratios


def _edge_outside(part: Component, pars: dict[str, float], band: Band) -> bool:
    """Check the two intrinsic tips of a named feature along its nominal major axis."""
    key = {"lens": "a", "ferrers": "a", "ring": "r0", "core_sersic": "rb", "broken_exponential": "rb"}.get(part.profile)
    if key is None:
        return False
    pa = np.deg2rad(pars["pa"])
    radii = np.array([pars[key], -pars[key]]) / angular_scale(np.array([0.0, np.pi]), 2.0, part.modes)
    x, y = band.grid.centres
    for axis, widths, centre, direction in (
        (x, band.grid.dx, pars["x0"], np.cos(pa)),
        (y, band.grid.dy, pars["y0"], np.sin(pa)),
    ):
        # Exterior PSF pixels have the same width as the adjacent detector cell.
        ends = axis[[0, -1]]
        half = widths[[0, -1]] / 2
        tips = centre + radii * direction
        if np.min(tips) < np.min(ends - half) or np.max(tips) > np.max(ends + half):
            return True
    return False


def _ratios(
    flux: dict[str, float], roles: dict[str, str], jacobian: np.ndarray, covariance: np.ndarray
) -> tuple[dict[str, float], dict[str, float]]:
    """Propagate the full covariance, including ties and finite-aperture response."""
    ratios = _role_ratios(flux, roles)
    errors: dict[str, float] = {}
    total = sum(flux.values())
    for role, label in _LABELS.items():
        if label not in ratios:
            continue
        if not total:
            errors[label] = np.nan
            continue
        selected = np.array([roles[k] == role for k in flux])
        value = ratios[label]
        gradient = ((selected - value) / total) @ jacobian
        used = gradient != 0
        g = gradient[used]
        variance = g @ covariance[np.ix_(used, used)] @ g
        errors[label] = float(np.sqrt(np.maximum(0, variance)))
    return ratios, errors


def _measure_band(
    problem: Problem, b: Band, values: dict[str, float], estimates: dict[str, Any], aperture_derivative: np.ndarray
) -> BandFit:
    basis = problem.basis(b, values)
    bg = b.background.copy()
    for term, v in problem.sky[b.name].items():
        bg += v * values[term]
    im = b.image
    model = bg.copy()
    maps = {}
    flux = {}
    finite = {}
    specs = {}
    roles = {}
    covariance = estimates["covariance"]
    warnings = {}
    coverage = {}
    jacobian = np.zeros_like(aperture_derivative)
    for i, part in enumerate(problem.parts):
        name = part.name
        key = by_band(name + ".flux", b.name)
        f = flux[name] = values[key]
        root = problem.params.roots[key]
        if root in problem.index:
            jacobian[i, problem.index[root]] = 1
        roles[name] = part.role
        local = []
        pars = geometry(part, values)
        parameters = [key] + [f"{name}.{k}" for k in pars]
        if any(k in estimates["unidentified"] for k in parameters):
            local.append("unidentified")
        if any(problem.params.roots[k] in estimates["at_bound"] for k in parameters):
            local.append("at_bound")
        coverage[name] = b.integrate(basis[key], b.valid)
        if not coverage[name]:
            local.append("no_response")
        if _edge_outside(part, pars, b):
            local.append("edge_outside_frame")
        if estimates["log_likelihood"] is not None and f < 2 * estimates["stderr"][key]:
            local.append("weak_flux")
        warnings[name] = tuple(local)
        data = f * basis[key]
        maps[name] = im._derived(data, "photometric_component", {"name": name})
        specs[name] = {"profile": part.profile, "role": part.role, "flux": f, **pars}
        if part.modes:
            specs[name]["fourier"] = part.modes
        finite[name] = b.integrate(data)
        model += data
    total, aperture = _fractions(flux), _fractions(finite)
    ratios, errors = _ratios(flux, roles, jacobian, covariance)
    finite_ratios, finite_errors = _ratios(finite, roles, aperture_derivative, covariance)
    return BandFit(
        im._derived(model, "photometric_model"),
        im._derived(bg, "photometric_sky"),
        im._derived(np.where(b.valid, im.data - model, np.nan), "photometric_residual"),
        maps,
        b.valid,
        b.aperture,
        flux,
        finite,
        total,
        aperture,
        ratios,
        finite_ratios,
        errors,
        finite_errors,
        warnings,
        coverage,
        specs,
        b.grid.kernel,
        flux_unit(im, problem.bands[0].image, b.grid.surface_brightness),
        b.softening,
    )


def measure(problem: Problem, solution: Solution, kind: str) -> PhotometricFit:
    values = problem.params.expand(solution.x)
    first = problem.bands[0]
    coordinate_unit = unit_label_for_storage(first.image.x_units)
    estimates, aperture = diagnostics(problem, solution)
    trials = tuple({**t, "ratios": _trial_ratios(problem, t)} for t in solution.trials)
    for key in trials[0]["ratios"]:
        ratios = [t["ratios"][key] for t in trials if t["success"] and np.isfinite(t["ratios"][key])]
        estimates["start_scatter"][key] = float(np.std(ratios, ddof=1)) if len(ratios) > 1 else np.nan
    p = problem.params
    bounds = {
        name: (float(lo), float(hi))
        for name, lo, hi in zip(p.names, p.low * p.scale + p.origin, p.high * p.scale + p.origin, strict=True)
    }
    return PhotometricFit(
        bands={b.name: _measure_band(problem, b, values, estimates, aperture[b.name]) for b in problem.bands},
        fixed=p.fixed.copy(),
        ties={k: v for k, v in p.roots.items() if k != v},
        bounds=bounds,
        kind=kind,
        coordinate_unit=coordinate_unit,
        surface_brightness=first.grid.surface_brightness,
        order=first.grid.order,
        names=problem.params.names,
        params=values,
        objective="custom" if callable(first.objective) else first.objective,
        backend=solution.backend,
        success=solution.success,
        trials=trials,
        best=solution.best,
        fingerprint=fingerprint(problem, kind),
        **estimates,
    )
